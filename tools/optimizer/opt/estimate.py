"""Estimator inputs: the measured machine numbers, the user's caps and the calibration records measured here.

Memory comes from llama.cpp's own dry run (opt.memory); this module only gathers the measured rates (from the
profile hwdetect wrote on this machine) and picks the calibration record of the most similar measured model.
A speed without a calibration is a roofline over the measured bandwidth and is labelled an uncalibrated upper bound.
"""


# ------------------------------------------------------------------------------------------------ machine inputs
def machine(profile, caps=None, margin_frac=0.0, ram=None):
    """The measured numbers the estimator may use, plus the user's caps. Missing measurements stay None.
    ram: the RAM budget record (opt.rambudget, read on a quiet machine); the profile's free-RAM snapshot is never used
    for planning, it may have been taken while another job held memory."""
    caps = caps or {}
    gpu = next((g for g in profile.get("gpus", []) if g.get("vendor") == "NVIDIA"), None)
    gm = (gpu or {}).get("measured") or {}
    mem = profile.get("memory") or {}
    mm = mem.get("measured") or {}
    ssd = (profile.get("measurements") or {}).get("ssd") or {}
    vram_free = gm.get("vram_free_mib_with_context")
    paths = ((profile.get("measurements") or {}).get("paths") or {}).get("gbps") or {}
    m = {
        "gpu_name": (gpu or {}).get("name"),
        "vram_free_mib": vram_free,
        "vram_read_gbps": gm.get("vram_read_gbps"),
        "h2d_pinned_gbps": gm.get("h2d_pinned_gbps"),
        "h2d_pageable_gbps": gm.get("h2d_pageable_gbps"),
        "ram_read_gbps_p": mm.get("read_gbps_p_cores_stream") or mm.get("read_gbps_max"),
        "ram_read_gbps_all": mm.get("read_gbps_all_cores_stream") or mm.get("read_gbps_max"),
        "ram_total_bytes": mem.get("total_bytes"),
        "ram_available_bytes": mem.get("available_bytes"),
        "ssd_gbps": ssd.get("cold_random_1mib_8threads_gbps") or ((ssd.get("gbps") or {}).get("random 1 MiB x 8 threads")),
        # bench/paths: the transfer paths an offloaded model uses (None when not measured)
        "ssd_odirect_gbps": paths.get("SSD->RAM O_DIRECT 4 threads"),
        "ssd_to_vram_gbps": paths.get("SSD->VRAM O_DIRECT 4 threads"),
        "h2d_pinned_alone_gbps": paths.get("RAM->VRAM pinned alone"),
        "h2d_under_cpu_load_gbps": paths.get("RAM->VRAM pinned under 8-thread RAM stream"),
        "ram_stream_during_h2d_gbps": paths.get("RAM stream 8 threads during RAM->VRAM"),
        "h2d_expert_piece_gbps": {k.split()[2]: v for k, v in paths.items() if k.startswith("RAM->VRAM pinned") and "pieces" in k},
        "p_cores": len(((profile.get("cpu") or {}).get("hybrid") or {}).get("p_cores") or []) or (profile.get("cpu") or {}).get("physical_cores"),
        "cores": (profile.get("cpu") or {}).get("physical_cores"),
    }
    m["vram_budget_mib"] = None
    if vram_free:
        b = min(vram_free, caps.get("vram_mib") or vram_free)
        m["vram_budget_mib"] = int(b - b * (margin_frac or 0))
    m["ram_budget_bytes"] = (ram or {}).get("budget_bytes")
    m["ram_budget_source"] = (ram or {}).get("kind") or "not measured (run ram-budget)"
    return m


# ------------------------------------------------------------------------------------------------ calibration
def calib_key(facts):
    """Calibration class: architecture + dominant weight type. A measured model calibrates others of the same class;
    the match level is reported with the estimate."""
    types = facts.get("types_by_group") or {}
    w = {}
    for g in ("attn", "ffn_dense", "routed", "shexp"):
        for t, b in (types.get(g) or {}).items():
            w[t] = w.get(t, 0) + b
    dom = max(w.items(), key=lambda kv: kv[1])[0] if w else None
    return {"arch": facts.get("arch"), "dom_type": dom, "moe": bool(facts.get("n_expert"))}


def pick_calibration(calibs, facts):
    """Best matching calibration record: same arch and type > same arch > same type > any. Returns (rec, level)."""
    calibs = [c for c in (calibs or []) if c.get("e_gpu_decode")]   # spill-only records calibrate the CPU part only
    if not calibs:
        return None, "none"
    k = calib_key(facts)

    def score(c):
        ck = c.get("key") or {}
        return (ck.get("arch") == k["arch"]) * 2 + (ck.get("dom_type") == k["dom_type"]) * 1 + (ck.get("moe") == k["moe"]) * 0.5
    best = max(calibs, key=score)
    s = score(best)
    level = {3.5: "same arch and weight type", 2.5: "same arch", 3: "same arch and weight type", 2: "same arch",
             1.5: "same weight type", 1: "same weight type", 0.5: "different arch and type", 0: "different arch and type"}.get(s, "partial")
    return best, level
