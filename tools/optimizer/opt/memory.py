"""Memory sizing by llama.cpp itself: `llama-fit-params --fit-print on` runs the loader and context set-up as a dry
run (no weights read) and prints the projected bytes per device: model, context (KV + recurrent state), compute.

It works on the real file or on a sparse "header-only" file: the real header (range-read for a remote model) followed
by a hole up to the real file size, so the loader's bounds checks pass while no weight byte exists on disk.

What the projection does not include is measured by the autotune and learned per (model, ubatch, switches): the CUDA
context, the CUDA pool's scratch for some kernels and allocator slack ("unaccounted" = measured peak - projection).
"""
import os
import re

from .common import run
from .phantom import header_bytes


def sparse_header_file(src, header, out_path):
    """Write the real header and extend the file to its real size without writing data (a sparse file)."""
    if os.path.exists(out_path) and os.path.getsize(out_path) == header["file_size"]:
        return out_path
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    hb = header_bytes(src, header["data_start"])
    with open(out_path + ".partial", "wb") as f:
        f.write(hb)
        f.truncate(header["file_size"])
    os.replace(out_path + ".partial", out_path)
    return out_path


def sparse_shard_files(hf, repo, revision, files, shards, out_dir):
    """One sparse header-only file per shard under the real shard names (the loader finds the others by name).
    files: [(path, size, sha)] of the quant; shards: per-shard {data_start, file_size} (opt.gguf.merge_shards'
    shard_files). Only each shard's header is range-read. Returns the first shard's path (what llama-fit-params gets)."""
    from .hf import RemoteSource
    for fl, info in zip(files, shards):
        sparse_header_file(RemoteSource(hf, repo, fl[0], revision, fl[1]), info, os.path.join(out_dir, os.path.basename(fl[0])))
    return os.path.join(out_dir, os.path.basename(files[0][0]))


LINE = re.compile(r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")


def project(bin_dir, model_path, args, timeout=300):
    """Dry-run projection. args: run settings (-c, -ctk, -ctv, -ub, -b, -fa, -ngl, -ot, --spec-*, ...).
    Returns {"devices": {name: {"model_mib", "context_mib", "compute_mib"}}, "ok", "stderr_tail"}."""
    exe = os.path.join(bin_dir, "llama-fit-params")
    cmd = [exe, "-m", model_path, "--fit-print", "on", "-fit", "off"] + [str(a) for a in args]
    rc, out, err = run(cmd, timeout=timeout)
    devs = {}
    for line in (out or "").splitlines():
        m = LINE.match(line.strip())
        if m:
            devs[m.group(1)] = {"model_mib": int(m.group(2)), "context_mib": int(m.group(3)), "compute_mib": int(m.group(4))}
    if not devs:
        # some builds print only with --fit on; retry once without -fit off
        cmd2 = [c for c in cmd if c not in ("-fit", "off")]
        rc, out, err = run(cmd2, timeout=timeout)
        for line in (out or "").splitlines():
            m = LINE.match(line.strip())
            if m:
                devs[m.group(1)] = {"model_mib": int(m.group(2)), "context_mib": int(m.group(3)), "compute_mib": int(m.group(4))}
    return {"cmd": cmd, "ok": bool(devs), "devices": devs, "stderr_tail": (err or "")[-1500:] if not devs else ""}


def gpu_device(proj):
    for name in proj.get("devices", {}):
        if name.upper().startswith(("CUDA", "ROCM", "VULKAN", "METAL", "SYCL")):
            return name
    return None


def context_slope(bin_dir, model_path, base_args, ctx_a, ctx_b):
    """KV+state bytes per token on the GPU from two projections (linear in context for full-attention layers;
    SWA and recurrent parts show up in the intercept). Returns (mib_at_a, mib_per_token, compute_mib, model_mib)."""
    pa = project(bin_dir, model_path, base_args + ["-c", ctx_a])
    pb = project(bin_dir, model_path, base_args + ["-c", ctx_b])
    da, db = gpu_device(pa), gpu_device(pb)
    if not (pa["ok"] and pb["ok"] and da and db):
        return None
    a, b = pa["devices"][da], pb["devices"][db]
    slope = (b["context_mib"] - a["context_mib"]) / float(ctx_b - ctx_a)
    return {"device": da, "context_mib_at_a": a["context_mib"], "ctx_a": ctx_a, "mib_per_token": slope,
            "compute_mib": max(a["compute_mib"], b["compute_mib"]), "model_mib": a["model_mib"],
            "host_model_mib": (pa["devices"].get("Host") or {}).get("model_mib")}
