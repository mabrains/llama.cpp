"""Stage C dry runs per KV option (P1a-T04b): for every option of `longctx.kv_options`, two `llama-fit-params --fit-print on`
projections at the `slope_ctx_points` contexts give the option's memory slopes, which `longctx.plan` consumes.

Record per option (bytes; the projection prints whole MiB, so a slope has MiB / ctx-span resolution):
  {key, k, v, bias, nkvo, coverage, args, vram_per_token, ram_per_token, fixed_vram, fixed_ram,
   compute_vram_per_token, compute_vram_fixed, compute_ram_per_token, compute_ram_fixed, model_vram, model_ram, compute_vram, compute_ram}
or {key, ..., skipped: <reason>}. `vram_per_token` / `fixed_vram` come from the GPU device's context column, `ram_per_token` /
`fixed_ram` from the Host column (the KV cache of -nkvo lives there; fixed = the part that does not grow with the context:
sliding-window and recurrent state). The compute columns grow with the context too (the KQ mask is a [n_kv, n_ubatch] graph
input in the host compute buffer, and the GPU split gets a copy): they are fitted the same way per device
(`compute_*_per_token`, `compute_*_fixed`; a slope that comes out negative is 0, the fixed part then the larger value).
`model_vram` / `model_ram` are the model columns at the first context; `compute_vram` / `compute_ram` keep the larger of the two
projected compute values for reference (records made before the compute slopes were fitted carry only those).
"""
import os

from . import kvbias, memory
from .common import file_sha256_cached

MIB = 1 << 20
HOST = "Host"


def option_key(opt):
    return "%s-%s%s%s" % (opt["k"], opt["v"], "+bias" if opt.get("bias") else "", "+nkvo" if opt.get("nkvo") else "")


def option_args(opt, bias_path=None):
    """Flags of one option: -ctk/-ctv, --kv-mean-center FILE (bias), -nkvo."""
    a = ["-ctk", opt["k"], "-ctv", opt["v"]]
    if opt.get("bias"):
        a += ["--kv-mean-center", bias_path]
    if opt.get("nkvo"):
        a.append("-nkvo")
    return a


def find_bias(work, bin_dir, model):
    """The cached bias file for (model, build) from the kv-bias step, or None; never generates one."""
    try:
        d = kvbias.cache_dir(work, file_sha256_cached(model, work), kvbias.build_tag(bin_dir))
    except (OSError, ValueError):
        return None
    p = os.path.join(d, kvbias.BIAS_NAME)
    return p if os.path.exists(p) and os.path.getsize(p) > 0 and os.path.exists(os.path.join(d, kvbias.META_NAME)) else None


def slopes_from(pa, pb, ctx_a, ctx_b):
    """Slopes from two projections (memory.project results) at ctx_a < ctx_b; None when a projection failed or has no GPU."""
    da, db = memory.gpu_device(pa), memory.gpu_device(pb)
    if not (pa.get("ok") and pb.get("ok") and da and db) or ctx_b <= ctx_a:
        return None
    ga, gb = pa["devices"][da], pb["devices"][db]
    ha, hb = pa["devices"].get(HOST) or {}, pb["devices"].get(HOST) or {}
    span = float(ctx_b - ctx_a)
    v_slope = (gb["context_mib"] - ga["context_mib"]) / span
    r_slope = ((hb.get("context_mib") or 0) - (ha.get("context_mib") or 0)) / span
    cv_a, cv_b = ga["compute_mib"], gb["compute_mib"]
    cr_a, cr_b = ha.get("compute_mib") or 0, hb.get("compute_mib") or 0
    cv_slope, cr_slope = max(0.0, (cv_b - cv_a) / span), max(0.0, (cr_b - cr_a) / span)
    return {"device": da, "ctx_points": [ctx_a, ctx_b],
            "vram_per_token": v_slope * MIB, "ram_per_token": r_slope * MIB,
            "fixed_vram": (ga["context_mib"] - v_slope * ctx_a) * MIB, "fixed_ram": ((ha.get("context_mib") or 0) - r_slope * ctx_a) * MIB,
            "compute_vram_per_token": cv_slope * MIB,
            "compute_vram_fixed": ((cv_a - cv_slope * ctx_a) if cv_slope else max(cv_a, cv_b)) * MIB,
            "compute_ram_per_token": cr_slope * MIB,
            "compute_ram_fixed": ((cr_a - cr_slope * ctx_a) if cr_slope else max(cr_a, cr_b)) * MIB,
            "model_vram": ga["model_mib"] * MIB, "compute_vram": max(cv_a, cv_b) * MIB,
            "model_ram": (ha.get("model_mib") or 0) * MIB, "compute_ram": max(cr_a, cr_b) * MIB}


def run(bin_dir, model, base_args, options, work, ctx_points, project=None):
    """Two dry runs per option at ctx_points. `base_args`: the placement and batch flags (-ngl, -fa, -ub, ...), without -c or KV
    flags. Returns a list of per-option records (see the module docstring)."""
    project = project or memory.project
    ca, cb = sorted(int(c) for c in ctx_points)[:2]
    bias = None
    out = []
    for opt in options:
        rec = {"key": option_key(opt), "k": opt["k"], "v": opt["v"], "bias": bool(opt.get("bias")), "nkvo": bool(opt.get("nkvo")),
               "coverage": opt.get("coverage")}
        if opt.get("bias"):
            bias = bias or find_bias(work, bin_dir, model)
            if not bias:
                rec["skipped"] = "no KV bias file cached for this model and build (run the kv-bias step first)"
                out.append(rec)
                continue
        args = option_args(opt, bias)
        rec["args"] = args
        pa = project(bin_dir, model, list(base_args) + args + ["-c", ca])
        pb = project(bin_dir, model, list(base_args) + args + ["-c", cb])
        s = slopes_from(pa, pb, ca, cb)
        if s is None:
            rec["skipped"] = "dry run failed: " + ((pa if not pa.get("ok") else pb).get("stderr_tail") or "no projection")[-200:]
        else:
            rec.update(s)
        out.append(rec)
    return out
