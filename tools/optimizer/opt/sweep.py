"""Speed sweep on synthetic models: measured tok/s per (variant, KV type, context) on this machine, no weights needed.

For each chosen variant of the models step (it must have been analysed, so its header and fit plan exist):
  1. a synthetic copy is written (opt.synth: the real header, random valid blocks; lookup tables as holes);
  2. at every planned point, the placement the models step found (a MoE: -ngl 999 -ncmoe n with the most expert
     layers on the GPU that fit that context; a model that fits VRAM: all on the GPU) is measured: llama-bench prompt
     (pp) and decode (tg) at depth 0 with repetitions, then llama-batched-bench: parallel requests at a short prompt
     (sweep_parallel; aggregate decode tok/s), and the context's KV size shared by n parallel long requests (each
     prompt ctx/n tokens: prefill rate, time to first token, then decode; n = 1 is one request filling the context);
  3. the copy is deleted (unless keep_synthetic).
A variant listed in sweep_local_files is measured on that real local file instead (never deleted); its runs are kept
apart from a synthetic twin's ("fill"), so the two can be compared, and the best setup uses the real one. Before the
points, the routing check (opt.routecheck) decodes a few tokens: a synthetic copy whose activations are not finite or
whose MoE routing collapsed is not measured.
Every test lands in the measurement store as 'synthetic-measured' (a real file: 'measured'). The best setup per
context comes out ranked by decode speed at that context, with the highest-quality variant that stays within
sweep_quality_slack of it.
"""
import os

from . import bench, estimate, modelinfo, models, probe, quiet, routecheck, store, synth
from .common import MIB, TREE_DIR, cgroup_memory, log, now_iso, read_json, run as run_cmd, write_json
from .hf import RemoteSource


def plan_points(fit, kvs, ctxs, default_ctxs):
    """(kv, ctx, placement args, kind, plan row) for one variant's fit row."""
    out = []
    moe = fit.get("moe_offload") or {}
    for kv in kvs:
        r = (moe.get("by_kv") or {}).get(kv)
        if r:
            for c, a in sorted(r["at_ctx"].items(), key=lambda x: int(x[0])):
                if a.get("fits") and (not ctxs or int(c) in ctxs):
                    out.append((kv, int(c), a["placement"].split(), "moe-plan", a))
            continue
        v = (fit.get("ctx_by_kv") or {}).get(kv)
        if v and v.get("vram_only_ctx"):
            for c in sorted(ctxs or default_ctxs):
                if c <= v["vram_only_ctx"]:
                    out.append((kv, int(c), ["-ngl", "999", "-ub", str(v["ub"])], "vram", None))
    return out


def data_heavy(shard, holes):
    """A shard is worth reading into the page cache before measuring when most of it is tensors that are not lookup
    tables read a few rows per token (holes in a synthetic copy)."""
    return sum(t[4] for t in shard["tensors"] if t[0] not in holes) >= shard["file_size"] // 2


def local_shards(local, files, shards):
    """Paths of a real local copy of a variant's shards, next to the given first-shard path, or (None, why) when a
    shard is missing or its size differs from the header's."""
    d = os.path.dirname(os.path.abspath(os.path.expanduser(local)))
    paths = [os.path.join(d, os.path.basename(fl)) for fl in files]
    for p_, sh in zip(paths, shards):
        if not os.path.exists(p_):
            return None, "missing %s" % p_
        size = os.path.getsize(p_)
        if sh.get("file_size") is None:
            # a header read without the repo listing's sizes (a fresh work dir): the copy must hold every tensor
            need = sh.get("data_start", 0) + max((t[3] + t[4] for t in sh["tensors"]), default=0)
            if size < need:
                return None, "%s is %d bytes, its tensors end at byte %d" % (p_, size, need)
            sh["file_size"] = size
        elif size != sh["file_size"]:
            return None, "%s is %d bytes, the header says %d" % (p_, size, sh["file_size"])
    return paths, None


def _ts(rows, prompt, gen):
    for r in rows or []:
        if int(r.get("n_prompt") or 0) == prompt and int(r.get("n_gen") or 0) == gen:
            return r.get("avg_ts"), r.get("stddev_ts")
    return None, None


def run(s, picks=None, kvs=None, ctxs=None):
    from . import modelsflow as mf
    mj = read_json(s.state.get("models", "")) or {}
    picks = list(picks or s.cfg.get("sweep_variants") or [])
    if not picks:
        log("sweep: nothing to measure (config sweep_variants or --variants)")
        return {}
    kvs = list(kvs or s.cfg.get("sweep_kv") or ["q8_0"])
    ctxs = [int(c) for c in (ctxs or s.cfg.get("sweep_ctx") or [])]
    P, G = int(s.cfg.get("bench_prompt") or 512), int(s.cfg.get("bench_gen") or 128)
    reps = int(s.cfg.get("bench_reps") or 3)
    par = [int(x) for x in (s.cfg.get("sweep_parallel") or [1, 2, 4])]
    prof = s.profile() or {}
    th, th_why = probe.threads_rule(prof)
    bin_dir = mf._bin(s)
    hf = mf._hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    wd = os.path.join(s.work, "synthetic")
    out_path = os.path.join(s.work, "sweep.json")
    res = read_json(out_path) or {"runs": []}

    def wait(instant=True):
        # after the first check every wait follows this tool's own work (writes, reads, runs), which the 1-minute load
        # average still counts: judge by the CPUs busy now
        return quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800), instant=instant)

    wait(instant=False)
    for pick in picks:
        base, v = mf._find_variant(mj, pick)
        if not v or "error" in v:
            log("sweep: %s is not an analysed variant (run the models step first)" % pick)
            continue
        fit = v.get("fit") or {}
        pts = plan_points(fit, kvs, ctxs, s.cfg.get("moe_ctx_targets") or [])
        if not pts:
            log("sweep: no planned point for %s (KV %s)" % (pick, ",".join(kvs)))
            continue
        h = an.remote_header(v["repo"], v["revision"], [(p_, None, None) for p_ in v["files"]])
        f = modelinfo.facts_from_header(h)
        holes = [t[0] for t in h["tensors"] if modelinfo.classify(t[0], None, f["n_main"]) == "per_layer_embd"]
        shards = synth.shard_headers(h)
        local = (s.cfg.get("sweep_local_files") or {}).get(pick)
        vd = os.path.join(wd, v["repo"].replace("/", "__"))
        paths, data_paths = [], []   # paths: synthetic shards this run wrote, deleted at the end (never a real file)
        try:
            if local:
                lpaths, why = local_shards(local, v["files"], shards)
                if not lpaths:
                    log("sweep: %s: local file not usable (%s)" % (pick, why))
                    continue
                model, fill = lpaths[0], "real file"
                data_paths = [p_ for p_, sh in zip(lpaths, shards) if data_heavy(sh, holes)]
            else:
                pool = synth.pools(bin_dir, {t[2] for t in h["tensors"]}, tensors={(t[0], t[2]) for t in h["tensors"]})
                for fl, sh in zip(v["files"], shards):
                    sp = os.path.join(s.work, "sparse", v["repo"].replace("/", "__"), os.path.basename(fl))
                    src = synth.LocalSource(sp) if os.path.exists(sp) else RemoteSource(hf, v["repo"], fl, v["revision"], sh["file_size"])
                    w = synth.write_synthetic(src, sh, os.path.join(vd, os.path.basename(fl)), s.cfg, pool, holes)
                    paths.append(w["path"])
                    if w["data_bytes"] >= w["bytes"] // 2:
                        data_paths.append(w["path"])
                model, fill = paths[0], "synthetic (opt.synth)"
                store.register_phantom(model, {"sha256": (v.get("sha256") or [None])[0], "repo": v["repo"], "revision": v["revision"],
                                               "quant": v["quant"], "arch": v.get("arch"), "phantom_of": v["files"][0], "fill": "synthetic"})
            # O_DIRECT writes leave nothing in the page cache: read the data shards once, as a served model would be
            log("sweep: %.1f GiB read into the page cache" % (synth.preread(data_paths) / 2 ** 30))
            rcheck = None
            if s.cfg.get("sweep_route_check", True):
                wait()
                rcheck = routecheck.check(bin_dir, s.work, model, pts[0][2], th, synthetic=not local)
                res.setdefault("route_checks", {})["%s|%s" % (pick, fill)] = dict(rcheck, at=now_iso())
                write_json(out_path, res)
                if rcheck["ok"] is False and not local:
                    log("sweep: %s not measured: its synthetic copy failed the routing check (%s)" % (pick, rcheck["why"]))
                    continue
            name = "%s-%s" % (base.split("/")[-1].lower(), v["quant"].lower())
            if local:
                name += "-real"
            for kv, ctx, pargs, kind, plan in pts:
                args = pargs + ["-fa", "on", "-ctk", kv, "-ctv", kv, "-t", th]
                tag = "%s_%s_%d" % (name, kv, ctx)
                # unrecorded warm-up at this placement: a prompt touches every expert, so the timed runs do not pay
                # for first-touch page faults of the mapped weights
                wait()
                run_cmd([os.path.join(bin_dir, "llama-bench"), "-m", model, "-o", "jsonl"] + bench.bench_argv(args)
                        + ["-p", str(P), "-n", "16", "-r", "1"], timeout=1800)
                wait()
                rows0, rec0 = bench.llama_bench(bin_dir, model, args + ["-p", P, "-n", G, "-r", reps],
                                                log_path=os.path.join(wd, "logs", tag + "_d0.log"))
                # llama-batched-bench, the context's KV size shared by n requests (each prompt ctx/n - G tokens, then G
                # decoded tokens each), so every n fits the placement planned for this context. The first process also
                # runs the short-prompt parallel requests; later ones load the model again (one fill each, no extras)
                to = int(max(3600, ctx / 30))
                bruns, recs = [], []
                for n in par:
                    wait()
                    npp = [P, ctx - G] if n == min(par) else [ctx // n - G]
                    npl = par if n == min(par) else [n]
                    rows_b, rec_b = bench.batched_bench(bin_dir, model, args, npp, [G], npl, ctx, timeout=to,
                                                        log_path=os.path.join(wd, "logs", "%s_batched_x%d.log" % (tag, n)))
                    bruns += rows_b
                    recs.append(rec_b)
                pp, pp_sd = _ts(rows0, P, 0)
                tg0, tg0_sd = _ts(rows0, 0, G)
                parallel = {str(r["pl"]): {"decode_tok_s": r.get("speed_tg"), "prefill_tok_s": r.get("speed_pp")}
                            for r in bruns if r.get("pp") == P}
                longp = {}
                for n in par:
                    r = next((x for x in bruns if x.get("pl") == n and x.get("pp") == (ctx - G if n == 1 else ctx // n - G)), None)
                    if r:
                        longp[str(n)] = {"prompt_tokens_each": r["pp"], "decode_tok_s": r.get("speed_tg"),
                                         "decode_tok_s_each": round(r["speed_tg"] / n, 2) if r.get("speed_tg") else None,
                                         "prefill_tok_s": r.get("speed_pp"), "first_token_s": r.get("t_pp")}
                full = longp.get("1") or {}
                e = {"variant": pick, "repo": v["repo"], "quant": v["quant"], "base": base, "kv": kv, "ctx": ctx,
                     "kind": kind, "placement": " ".join(str(a) for a in pargs), "threads": th, "threads_rule": th_why,
                     "pp": pp, "pp_sd": pp_sd, "tg_short": tg0, "tg_short_sd": tg0_sd,
                     "tg_at_ctx": full.get("decode_tok_s"), "prefill_at_ctx": full.get("prefill_tok_s"),
                     "ttft_s_at_ctx": full.get("first_token_s"), "parallel_short": parallel, "parallel_long": longp,
                     "vram_peak_mib": max([x.get("vram_peak_mib") or 0 for x in [rec0] + recs]),
                     "rc": [rec0.get("rc")] + [x.get("rc") for x in recs],
                     "failure": rec0.get("failure") or next((x["failure"] for x in recs if x.get("failure")), None),
                     "quality_proxy": (v.get("quality_proxy") or {}).get("bpw_matmul"), "file_bytes": v.get("bytes"),
                     "store_ids": (rec0.get("store_ids") or []) + [i for x in recs for i in (x.get("store_ids") or [])], "at": now_iso(),
                     "fill": fill, "key": estimate.calib_key(f),
                     "routing_check": {k: rcheck.get(k) for k in ("ok", "why")} if rcheck else None}
                cg = (cgroup_memory() or {}).get("tightest")
                e["cgroup_memory_limit_mib"] = round(cg["limit_bytes"] / MIB) if cg else None
                if plan:
                    # ram_overflow_mib: the part of the RAM-placed weights beyond the RAM budget; it is paged from the
                    # SSD while decoding, so this run measures that mix, not an all-in-RAM placement
                    e.update({"expert_layers_on_gpu": plan.get("expert_layers_on_gpu"), "ram_resident_mib": plan.get("ram_resident_mib"),
                              "gpu_mib_projected": plan.get("gpu_mib_projected"), "decode_estimate": plan.get("decode_tps_short_estimate"),
                              "ram_overflow_mib": plan.get("ram_overflow_mib", 0), "ssd_paged_share": plan.get("ssd_paged_share", 0.0),
                              "read_per_token_mib": plan.get("read_per_token_mib")})
                res["runs"] = [r for r in res["runs"] if not (r["repo"] == e["repo"] and r["quant"] == e["quant"] and r["kv"] == kv
                                                              and r["ctx"] == ctx and r.get("fill") == fill)]
                res["runs"].append(e)
                log("sweep %s (%s) %s %d: pp %s, tg %s (depth 0); at %d: prefill %s tok/s (first token after %s s), tg %s; "
                    "parallel short %s; parallel long %s [%s]" % (
                        pick, fill, kv, ctx, pp, tg0, ctx, e["prefill_at_ctx"], e["ttft_s_at_ctx"], e["tg_at_ctx"],
                        {k: x["decode_tok_s"] for k, x in parallel.items()},
                        {k: (x["prompt_tokens_each"], x["decode_tok_s"]) for k, x in longp.items()}, e["placement"]))
                res["at"] = now_iso()
                write_json(out_path, res)
        finally:
            if not s.cfg.get("keep_synthetic"):
                for p_ in paths:
                    if os.path.exists(p_):
                        os.remove(p_)
                        log("synthetic shard deleted: %s" % p_)
    res["best"] = best(res["runs"], float(s.cfg.get("sweep_quality_slack") or 0.10))
    write_json(out_path, res)
    s.state["sweep"] = out_path
    s.save()
    return res


def best(runs, slack=0.10):
    """Per context: the fastest measured setup (one request filling the context, decode speed), the highest-quality one
    (bits per weight of the matmul weights, a proxy) whose decode speed is within `slack` of it, and the setup with
    the most aggregate decode throughput when the context's KV is shared by parallel long requests. A synthetic run is
    left out where a run on the real file exists for the same quant, KV type and context."""
    out = {}
    synthetic = lambda r: str(r.get("fill") or "").startswith("synthetic")  # noqa: E731
    ident = lambda r: (r.get("repo"), r.get("quant"), r.get("kv"), r.get("ctx"))  # noqa: E731
    real = {ident(r) for r in runs if not synthetic(r)}
    runs = [r for r in runs if not (synthetic(r) and ident(r) in real)]
    keys = ("quant", "kv", "placement", "fill", "tg_at_ctx", "tg_short", "pp", "prefill_at_ctx", "ttft_s_at_ctx", "parallel_short",
            "parallel_long", "ram_resident_mib", "ram_overflow_mib")
    pick = lambda r: {k: r.get(k) for k in keys}  # noqa: E731
    for ctx in sorted({r["ctx"] for r in runs}):
        rs = [r for r in runs if r["ctx"] == ctx and r.get("tg_at_ctx")]
        if not rs:
            continue
        fast = max(rs, key=lambda r: r["tg_at_ctx"])
        ok = [r for r in rs if r["tg_at_ctx"] >= fast["tg_at_ctx"] * (1 - slack)]
        qual = max(ok, key=lambda r: (r.get("quality_proxy") or 0, r["tg_at_ctx"]))
        out[str(ctx)] = {"fastest": pick(fast), "best_quality_within_slack": pick(qual), "slack": slack}
        par = [(r, n, x) for r in runs if r["ctx"] == ctx for n, x in (r.get("parallel_long") or {}).items() if x.get("decode_tok_s")]
        if par:
            r, n, x = max(par, key=lambda t: t[2]["decode_tok_s"])
            out[str(ctx)]["most_throughput_parallel_long"] = dict(pick(r), requests=int(n), **x)
    return out
