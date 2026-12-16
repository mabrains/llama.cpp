"""Run-configuration tuning for one model on one build: every number here is measured on this machine.

Stages (each candidate runs alone, one process at a time, with the load tag):
  A  short llama-bench over (KV type per bit class) x (ubatch ladder from the build default, halving): speed, peak
     VRAM, failures; the unaccounted VRAM (peak - llama.cpp's own projection) per (ubatch, switches) is learned here
  S  kernel switches: tristate env switches the backend reads (found in the source) whose name names one of the
     model's weight types, or that name no type (umbrella switches); each value measured at the best stage-A point
  C  context limit per configuration: computed from the projection slope and the learned unaccounted VRAM, then
     verified end to end with llama-bench -d (fills the context); on failure the context is reduced and re-verified
  D  drafting (when the model has a drafter): llama-server on the fixed prompt set, greedy; tok/s, acceptance, and
     agreement with the no-draft output (same-token rate, first divergence) - agreement, not quality
  V  vision (when a projector exists): projector on the GPU vs on the CPU: VRAM taken, image encode time
  R  reasoning controls: probe requests show which per-request controls the server honours for this model
"""
import base64
import json
import statistics
import os
import re
import struct
import time
import zlib

from . import bench, config, memory, probe, quiet
from .common import TOOL_DIR, TREE_DIR, log, now_iso, write_json
from .gguf import GGML_TYPES


def _bits(t):
    return probe.kv_bits(t)


def tristate_switches(tree=TREE_DIR):
    """Env switches read through the backend's tristate helper, with where they are read."""
    import glob
    out = {}
    for f in glob.glob(os.path.join(tree, "ggml", "src", "ggml-cuda", "**", "*.cu*"), recursive=True):
        txt = open(f, errors="replace").read()
        for m in re.finditer(r'ggml_cuda_env_tristate\("(GGML_CUDA_[A-Z0-9_]+)"\)', txt):
            out.setdefault(m.group(1), "%s:%d" % (os.path.relpath(f, tree), txt.count("\n", 0, m.start()) + 1))
    return out


def relevant_switches(facts, switches):
    """Rule: a switch is relevant when its name contains the leading token of one of the model's weight types
    (e.g. a type 'XYZ1_0' -> token 'XYZ1'), or when it names no weight type at all (an umbrella switch)."""
    type_tokens = {t.split("_")[0] for t in (facts.get("types") or {})}
    all_tokens = {v[0].split("_")[0] for v in GGML_TYPES.values()}
    out = []
    for name, where in sorted(switches.items()):
        parts = set(re.split(r"[_]", name.replace("GGML_CUDA_", "")))
        named = parts & all_tokens
        if not named or named & type_tokens:
            out.append({"name": name, "where": where, "why": "names model type %s" % ",".join(sorted(named & type_tokens))
                        if named else "umbrella switch (names no weight type)"})
    return out


def ub_ladder(bin_dir, lowest=64, default=None):
    d = probe.bench_default(bin_dir, "-ub")
    if d is None:
        log("ub_ladder: %s has no readable -ub default; starting at %s" % (bin_dir, default or 512))
    ub = int(d) if d is not None else int(default or 512)
    out = []
    while ub >= lowest:
        out.append(ub)
        ub //= 2
    return out


def run_bench(bin_dir, model, args, env, work, tag, reps=2, depth=0, prompt=512, gen=128, reuse=True):
    a = list(args) + ["-p", prompt, "-n", gen, "-r", reps] + (["-d", depth] if depth else [])
    rows, rec = bench.llama_bench(bin_dir, model, a, env=env, log_path=os.path.join(work, tag + ".log"), reuse=reuse)
    sm = bench.bench_summary(rows)
    pp = next((x for x in sm if x["test"].startswith("pp")), None)
    tg = next((x for x in sm if x["test"].startswith("tg")), None)
    return {"pp": pp and pp["tok_s"], "pp_sd": pp and pp["stddev"], "tg": tg and tg["tok_s"], "tg_sd": tg and tg["stddev"],
            "vram_peak_mib": rec["vram_peak_mib"], "vram_baseline_mib": rec["vram_baseline_mib"],
            "failure": rec["failure"] if not (rec["failure"] is None and rows) else None if rows else (rec["failure"] or "no output"),
            "seconds": rec["seconds"], "gpu_power": rec.get("gpu_power"), "depth": depth, "store_ids": rec.get("store_ids")}


def base_args(threads, ub, kv, ngl):
    return list(ngl) + ["-fa", "on", "-t", threads, "-ub", ub, "-b", max(ub, 2048), "-ctk", kv, "-ctv", kv]


def projection(bin_dir, sparse_or_real, ub, kv, ngl, ctx, extra=()):
    args = list(ngl) + ["-fa", "on", "-ub", ub, "-b", max(ub, 2048), "-ctk", kv, "-ctv", kv, "-c", ctx] + list(extra)
    p = memory.project(bin_dir, sparse_or_real, args)
    d = memory.gpu_device(p)
    return (p["devices"][d] if d else None), p


def tune_model(ctx):
    """ctx: dict(name, path, facts, bin_dir, profile, cfg, ui, work, budget_mib, ngl, threads, kv_types, drafters,
    projectors, template, caps). Returns the measured candidate list and the per-stage records."""
    name, path, bin_dir, work, cfg, ui = ctx["name"], ctx["path"], ctx["bin_dir"], ctx["work"], ctx["cfg"], ctx["ui"]
    wd = os.path.join(work, "runtune", name)
    os.makedirs(wd, exist_ok=True)
    P, G = cfg["bench_prompt"], cfg["bench_gen"]
    rec = {"model": name, "path": path, "bin_dir": bin_dir, "at": now_iso(), "stages": {}}
    th, ngl = ctx["threads"], ctx["ngl"]

    def guarded(fn, *a, **k):
        quiet.wait_quiet(ui, ignore_load=cfg.get("ignore_load"), max_wait_s=cfg.get("max_wait_s", 1800))
        return fn(*a, **k)

    # ---- stage A
    A = []
    for kv in ctx["kv_types"]:
        for ub in ub_ladder(bin_dir, cfg.get("ub_lowest") or 64, cfg.get("kv_slope_ub")):
            r = guarded(run_bench, bin_dir, path, base_args(th, ub, kv, ngl), {}, wd, "A_ub%d_%s" % (ub, kv), reps=2, prompt=P, gen=G)
            proj, _ = projection(bin_dir, path, ub, kv, ngl, P + G)
            if proj and r["vram_peak_mib"] is not None and r["vram_baseline_mib"] is not None and not r["failure"]:
                r["projected_mib"] = proj["model_mib"] + proj["context_mib"] + proj["compute_mib"]
                r["unaccounted_mib"] = r["vram_peak_mib"] - r["vram_baseline_mib"] - r["projected_mib"]
            r.update(ub=ub, kv=kv, env={})
            A.append(r)
            log("A %s ub=%d kv=%s: pp %s tg %s peak %s %s" % (name, ub, kv, r["pp"], r["tg"], r["vram_peak_mib"], r["failure"] or ""))
    rec["stages"]["A"] = A
    ok = [r for r in A if not r["failure"] and r["tg"]]
    if not ok:
        rec["error"] = "no configuration ran"
        write_json(os.path.join(wd, "runtune.json"), rec)
        return rec
    # ---- stage S: switches at the fastest prompt point of the largest-bit KV
    sw = relevant_switches(ctx["facts"], tristate_switches())
    rec["switch_candidates"] = sw
    best = max(ok, key=lambda r: (r["pp"] or 0))
    S = []
    for s_ in sw:
        for val in ("0", "1"):
            r = guarded(run_bench, bin_dir, path, base_args(th, best["ub"], best["kv"], ngl), {s_["name"]: val}, wd,
                        "S_%s_%s" % (s_["name"], val), reps=2, prompt=P, gen=G)
            proj, _ = projection(bin_dir, path, best["ub"], best["kv"], ngl, P + G)
            if proj and not r["failure"] and r["vram_peak_mib"] is not None:
                r["projected_mib"] = proj["model_mib"] + proj["context_mib"] + proj["compute_mib"]
                r["unaccounted_mib"] = r["vram_peak_mib"] - r["vram_baseline_mib"] - r["projected_mib"]
            r.update(ub=best["ub"], kv=best["kv"], env={s_["name"]: val})
            S.append(r)
            log("S %s %s=%s: pp %s tg %s peak %s %s" % (name, s_["name"], val, r["pp"], r["tg"], r["vram_peak_mib"], r["failure"] or ""))
    rec["stages"]["S"] = S
    # a switch value whose effect is within the noise (peak VRAM and both speeds) is not carried further
    nz = rec.setdefault("switch_effects", {})
    vn = max(1.0, statistics.pstdev([r["vram_peak_mib"] for r in A if r.get("vram_peak_mib")] or [0]))
    for r in S:
        if r.get("failure"):
            continue

        def rel(a, b): return abs(a - b) / b if a and b else 0
        null = abs((r.get("vram_peak_mib") or 0) - (best.get("vram_peak_mib") or 0)) <= vn and \
            rel(r.get("pp"), best.get("pp")) <= 2 * max(0.01, (best.get("pp_sd") or 0) / (best.get("pp") or 1)) and \
            rel(r.get("tg"), best.get("tg")) <= 2 * max(0.01, (best.get("tg_sd") or 0) / (best.get("tg") or 1))
        nz["%s=%s" % next(iter(r["env"].items()))] = "no measurable effect" if null else "effect"
    # threads: the rule's value against every core, at the best point (decode on a GPU-resident model mostly waits
    # on the GPU; a measured difference beyond the noise changes the choice)
    allc = (ctx["profile"].get("cpu") or {}).get("physical_cores") or os.cpu_count()
    T = []
    if allc and allc != th:
        for tv in (th, allc):
            r = guarded(run_bench, bin_dir, path, base_args(tv, best["ub"], best["kv"], ngl), {}, wd, "T_t%d" % tv, reps=2, prompt=P, gen=G)
            r.update(threads=tv, ub=best["ub"], kv=best["kv"], env={})
            T.append(r)
    rec["stages"]["T"] = T
    if len(T) == 2 and all(r.get("tg") for r in T):
        a, b = T
        noise = max((a.get("tg_sd") or 0) / a["tg"], (b.get("tg_sd") or 0) / b["tg"], 0.005)
        rec["threads_choice"] = {"rule": th, "all_cores": allc, "tg_rule": a["tg"], "tg_all": b["tg"],
                                 "chosen": allc if (b["tg"] - a["tg"]) / a["tg"] > 2 * noise else th}
        th = rec["threads_choice"]["chosen"]
        ctx["threads"] = th
    # the switch value that lowers the unaccounted (scratch) VRAM the most is also run across the ubatch ladder:
    # it moves VRAM from scratch to KV, so it can win at long context while losing at short context
    saving = []
    for s_ in sw:
        rows = [r for r in S if s_["name"] in r["env"] and not r["failure"]]
        if len(rows) == 2 and all(r.get("unaccounted_mib") is not None for r in rows):
            lo = min(rows, key=lambda r: r["unaccounted_mib"])
            hi = max(rows, key=lambda r: r["unaccounted_mib"])
            saving.append((hi["unaccounted_mib"] - lo["unaccounted_mib"], lo))
    extra = []
    noise_mib = max(1.0, statistics.pstdev([r["unaccounted_mib"] for r in A if r.get("unaccounted_mib") is not None] or [0]))
    if saving:
        gain, lo = max(saving, key=lambda x: x[0])
        rec["scratch_switch"] = {"env": lo["env"], "saving_mib": gain, "noise_mib": noise_mib}
        if gain > noise_mib:
            for kv in ctx["kv_types"]:
                for ub in ub_ladder(bin_dir, cfg.get("ub_lowest") or 64, cfg.get("kv_slope_ub")):
                    if kv == best["kv"] and ub == best["ub"]:
                        continue
                    r = guarded(run_bench, bin_dir, path, base_args(th, ub, kv, ngl), lo["env"], wd,
                                "S2_ub%d_%s_%s" % (ub, kv, "_".join("%s%s" % kv2 for kv2 in lo["env"].items())), reps=2, prompt=P, gen=G)
                    proj, _ = projection(bin_dir, path, ub, kv, ngl, P + G)
                    if proj and not r["failure"] and r["vram_peak_mib"] is not None:
                        r["projected_mib"] = proj["model_mib"] + proj["context_mib"] + proj["compute_mib"]
                        r["unaccounted_mib"] = r["vram_peak_mib"] - r["vram_baseline_mib"] - r["projected_mib"]
                    r.update(ub=ub, kv=kv, env=dict(lo["env"]))
                    extra.append(r)
    rec["stages"]["S2"] = extra
    points = [r for r in A + S + extra if not r["failure"] and r["tg"]]
    rec["stages"]["C"] = verify_contexts(ctx, rec, points, guarded)
    write_json(os.path.join(wd, "runtune.json"), rec)
    return rec


def _pareto_short(points, prefilter=True):
    """Points not dominated on (prompt speed, decode speed, -unaccounted VRAM, KV bits)."""
    def key(r):
        return (r["pp"] or 0, r["tg"] or 0, -(r.get("unaccounted_mib") or 0) - 0.0, _bits(r["kv"]) or 0)
    out = [] if prefilter else list(points)
    for r in (points if prefilter else []):
        k = key(r)
        dom = False
        for q in points:
            if q is r:
                continue
            kq = key(q)
            if all(a >= b for a, b in zip(kq, k)) and any(a > b for a, b in zip(kq, k)):
                dom = True
                break
        if not dom:
            out.append(r)
    # per (kv, env): the point with the smallest unaccounted VRAM (longest context) and the fastest prompt point
    lo, fast = {}, {}
    for r in out:
        key2 = (r["kv"], tuple(sorted(r["env"].items())))
        if key2 not in lo or (r.get("unaccounted_mib") or 0) < (lo[key2].get("unaccounted_mib") or 0):
            lo[key2] = r
        if key2 not in fast or (r["pp"] or 0) > (fast[key2]["pp"] or 0):
            fast[key2] = r
    sel = []
    for k, r in lo.items():
        sel.append(dict(r, _role="longest"))
        if fast[k] is not r:
            sel.append(dict(fast[k], _role="fastest"))
    return sel


# ------------------------------------------------------------------------------------------------ server stages
def tiny_png(w=64, h=64):
    """A small RGB test image (gradient), as a data URI, to make the server run the vision encoder."""
    raw = b"".join(b"\x00" + bytes([(x * 4) % 256 for x in range(w)] * 3)[:w * 3] for _ in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def long_document(n_words, seed=7):
    """Deterministic synthetic document (inventory-style records) of about n_words words."""
    import random
    rnd = random.Random(seed)
    items = ["copper wire", "steel bolts", "glass panels", "oak planks", "cotton rolls", "solar cells", "brass valves",
             "clay bricks", "rubber seals", "paper reams", "nylon rope", "zinc plates"]
    places = ["north depot", "harbour shed", "east yard", "river store", "hill warehouse", "old mill"]
    out, words = [], 0
    while words < n_words:
        it, pl, n = rnd.choice(items), rnd.choice(places), rnd.randint(3, 900)
        line = "On day %d the %s received %d units of %s, checked by team %s." % (rnd.randint(1, 365), pl, n, it, rnd.choice("ABCDEFG"))
        out.append(line)
        words += len(line.split())
    return " ".join(out)


def load_reasoning_tasks(cfg):
    """Generic reasoning tasks for the thinking-reserve measurement (stage K)."""
    p = cfg.get("reasoning_tasks") or os.path.join(TOOL_DIR, "prompts", "reasoning_tasks.json")
    with open(p) as f:
        return json.load(f)["prompts"], p


def load_prompts(cfg):
    p = cfg.get("prompt_set") or os.path.join(TOOL_DIR, "prompts", "prompts.json")
    with open(p) as f:
        prompts = json.load(f)["prompts"]
    for q in prompts:
        n = q.get("generate_long_document")
        if n:
            doc = long_document(n)
            q["messages"] = [dict(m, content=m["content"].replace("{document}", doc)) for m in q["messages"]]
    return prompts


def _chat(srv, messages, n_predict, extra=None, sampling="greedy", seed=1, timeout=900):
    """sampling: greedy (comparisons between runs) or server (the server's default sampling, what users get)."""
    body = {"messages": messages, "max_tokens": n_predict, "seed": seed, "stream": False}
    if sampling == "greedy":
        body.update({"temperature": 0, "top_k": 1})
    body.update(extra or {})
    t0 = time.time()
    r = srv.post("/v1/chat/completions", body, timeout=timeout)
    r["_wall_s"] = time.time() - t0
    return r


def server_run(bin_dir, model, args, env, prompts, port, logp, n_predict, timeout=900, sampling="greedy", seed=1, reuse=True,
               load_sensitive=True):
    """Start one server, run the prompt set (greedy by default), return timings per prompt plus peak VRAM. Each request
    is stored in the measurement store; a fully stored run (same build, model, args, prompts) is reused.
    load_sensitive=False: the caller uses only load-independent results (token counts), so a run stored under load is
    reused on a quiet machine too."""
    from . import store
    prompts = [dict(p, n_predict=p.get("n_predict", n_predict)) for p in prompts]
    if reuse:
        found = store.server_lookup(bin_dir, model, args, env, prompts, sampling, seed, load_sensitive=load_sensitive)
        if found:
            log("reusing %d stored request(s) for %s" % (len(found), os.path.basename(model)))
            res = [dict((r.get("results") or {}), id=(r.get("workload") or {}).get("prompt_id")) for r in found]
            rs = found[0].get("resources") or {}
            out = {"args": [str(a) for a in args], "env": env, "results": res, "vram_peak_mib": rs.get("vram_peak_mib"),
                   "vram_baseline_mib": rs.get("vram_baseline_mib"), "reused": [r["id"] for r in found], "store_ids": [r["id"] for r in found],
                   "log_path": found[0].get("log_path"), "log_tail": ((found[0].get("outcome") or {}).get("error") or "")}
            fails = [r for r in found if not (r.get("outcome") or {}).get("ok")]
            if fails and all(not (r.get("results") or {}).get("predicted_tps") for r in found):
                out["failure"] = (fails[0].get("outcome") or {}).get("failure")
            return out
    mach = store.machine() if store.enabled() else None
    out = {"args": [str(a) for a in args], "env": env, "results": []}
    with bench.Server(bin_dir, ["-m", model] + list(args), env=env, port=port, log_path=logp) as srv:
        if not srv.ready():
            out["failure"] = srv.failure
            out["log_tail"] = srv.log_tail()
            store.server_record(bin_dir, model, args, env, prompts, sampling, seed, out, logp, mach=mach)
            return out
        for p in prompts:
            try:
                r = _chat(srv, p["messages"], p.get("n_predict", n_predict), p.get("extra"), sampling, seed, timeout)
            except Exception as e:  # noqa: BLE001
                out["results"].append({"id": p["id"], "error": str(e)})
                # a crashing server outlives the failed request by seconds (crash handler): wait for it before the
                # next request; a live server only costs the wait
                if not srv.alive() or srv.wait_exit():
                    out["failure"] = "server died"
                    break
                continue
            t = r.get("timings") or {}
            msg = ((r.get("choices") or [{}])[0].get("message") or {})
            out["results"].append({"id": p["id"], "predicted_n": t.get("predicted_n"), "predicted_tps": t.get("predicted_per_second"),
                                   "prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"),
                                   "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                                   "content": msg.get("content"), "reasoning": msg.get("reasoning_content"),
                                   "finish": (r.get("choices") or [{}])[0].get("finish_reason"),
                                   "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                                   "wall_s": round(r.get("_wall_s") or 0, 1)})
        out["vram_peak_mib"] = srv.vs.peak() if srv.vs else None
        out["vram_baseline_mib"] = srv.vs.baseline() if srv.vs else None
        failed = any(x.get("error") for x in out["results"])
        if failed and srv.alive():
            # a crashing server outlives its failed request while the crash handler runs
            srv.wait_exit()
        if (failed or not srv.alive()) and (not out.get("failure") or out.get("failure") == "server died"):
            # a request failed or the server died: keep the log's end and say why (callers retry out-of-memory runs
            # with more room; an assert is a fault, not a matter of room)
            tail = srv.log_tail(3000)
            out["log_tail"] = tail
            if bench.is_oom_text(tail):
                out["failure"] = "oom"
            elif "GGML_ASSERT" in tail or "GGML_ABORT" in tail:
                m = re.search(r"[^\s/]+:\d+: (GGML_ASSERT\([^)]*\)|GGML_ABORT)[^\n]*", tail)
                out["failure"] = "assert: " + (m.group(0) if m else "GGML_ASSERT")
            else:
                out["failure"] = "server exited" if not srv.alive() else "requests failed"
    out["store_ids"] = [r["id"] for r in store.server_record(bin_dir, model, args, env, prompts, sampling, seed, out, logp, mach=mach)]
    return out


def tokens_agreement(bin_dir, model, a_texts, b_texts):
    """Same-token rate and first divergence between two greedy outputs (tokenized with the model's tokenizer via a
    vocab-only llama-tokenize run). Agreement, not quality."""
    res = []
    for a, b in zip(a_texts, b_texts):
        if a is None or b is None:
            res.append(None)
            continue
        ta = _tokenize(bin_dir, model, a)
        tb = _tokenize(bin_dir, model, b)
        n = min(len(ta), len(tb))
        first = next((i for i in range(n) if ta[i] != tb[i]), n if len(ta) == len(tb) else n)
        same = sum(1 for i in range(n) if ta[i] == tb[i])
        res.append({"tokens": [len(ta), len(tb)], "first_divergence": first, "same_token_rate": round(same / max(1, max(len(ta), len(tb))), 4),
                    "identical": ta == tb})
    return res


def _tokenize(bin_dir, model, text):
    import subprocess
    p = subprocess.run([os.path.join(bin_dir, "llama-tokenize"), "-m", model, "--ids", "--log-disable", "--no-bos", "--stdin"],
                       input=text, capture_output=True, text=True, timeout=120)
    m = re.search(r"\[([\d,\s]*)\]", p.stdout or "")
    return [int(x) for x in m.group(1).split(",") if x.strip()] if m else []


def candidates_for_c(points, effects=None):
    """Per (KV type, switch set): the point with the least unaccounted VRAM (longest context) and the fastest prompt
    point. No dominance pre-filter: a smaller KV type always buys context, so every KV type gets its own limit.
    Points whose switches all had no measurable effect in stage S are left out (they repeat the default point)."""
    eff = effects or {}
    keep = [p for p in points if not p.get("env") or any(eff.get("%s=%s" % kv) != "no measurable effect" for kv in p["env"].items())]
    return _pareto_short(keep, prefilter=False)


def verify_contexts(ctx, rec, points, guarded=None):
    """Stage C for every candidate not verified yet: limit computed from the dry-run slope and the measured
    unaccounted VRAM, then verified by filling the context (time-budgeted; beyond the budget computed and labelled)."""
    name, path, bin_dir, work, cfg = ctx["name"], ctx["path"], ctx["bin_dir"], ctx["work"], ctx["cfg"]
    wd = os.path.join(work, "runtune", name)
    P, G = cfg["bench_prompt"], cfg["bench_gen"]
    th, ngl = ctx["threads"], ctx["ngl"]
    if guarded is None:
        def guarded(fn, *a, **k):
            quiet.wait_quiet(ctx["ui"], ignore_load=cfg.get("ignore_load"), max_wait_s=cfg.get("max_wait_s", 1800))
            return fn(*a, **k)
    done = {(c["point"]["ub"], c["point"]["kv"], tuple(sorted(c["point"]["env"].items()))) for c in (rec["stages"].get("C") or [])}
    budget = ctx["budget_mib"]
    C = list(rec["stages"].get("C") or [])
    native_ok = {}          # KV type -> a point whose fill verified the native context
    for c in C:
        v = c.get("verified") or {}
        if v.get("ctx") and c.get("native_ctx") and v["ctx"] >= c["native_ctx"] and not v.get("computed_ctx"):
            native_ok[c["point"]["kv"]] = c
    for r in candidates_for_c(points, rec.get("switch_effects")):
        if (r["ub"], r["kv"], tuple(sorted(r["env"].items()))) in done:
            continue
        sl = memory.context_slope(bin_dir, path, list(ngl) + ["-fa", "on", "-ub", r["ub"], "-b", max(r["ub"], 2048),
                                                              "-ctk", r["kv"], "-ctv", r["kv"]], *ctx["cfg"]["slope_ctx_points"])
        if not sl or not sl["mib_per_token"]:
            continue
        unacc = r.get("unaccounted_mib") or 0
        room = budget - sl["model_mib"] - sl["compute_mib"] - unacc - (sl["context_mib_at_a"] - sl["mib_per_token"] * sl["ctx_a"])
        est = int(room / sl["mib_per_token"]) // 256 * 256
        native = ctx["facts"].get("native_ctx") or est
        target = min(est, native)
        # the native context was already verified with this KV type (or a wider one): a point whose computed limit
        # is also at or above native is capped there without another fill
        ref = native_ok.get(r["kv"]) or next((c for k, c in native_ok.items() if (_bits(k) or 0) >= (_bits(r["kv"]) or 99)), None)
        if ref is not None and est >= native:
            v = dict(ref["verified"], ctx_kind="capped at native context %d; verified by filling it with ub %s, KV %s" %
                     (native, ref["point"]["ub"], ref["point"]["kv"]), tg=ref["verified"].get("tg"))
            C.append({"point": {k: r[k] for k in ("ub", "kv", "env", "pp", "tg", "vram_peak_mib")}, "role": r.get("_role"),
                      "slope_mib_per_token": sl["mib_per_token"], "estimated_ctx": est, "native_ctx": native, "verified": v,
                      "tries": [], "unaccounted_mib": unacc})
            log("C %s ub=%d kv=%s env=%s: capped at native %d (computed %d)" % (name, r["ub"], r["kv"], r["env"], native, est))
            continue
        budget_s = (cfg.get("verify_budget_s") or 300) / (1.0 if r.get("_role") != "fastest" else 4.0)
        fill_cap = int((r["pp"] or 1) * budget_s) // 256 * 256
        computed = None
        if target - P - G > fill_cap:
            computed = target
            target = max(P + G + 256, fill_cap + P + G)
        v, tries, c = None, [], target
        for attempt in range(4):
            if c < P + G + 256:
                break
            vr = guarded(run_bench, bin_dir, path, base_args(th, r["ub"], r["kv"], ngl), r["env"], wd,
                         "C_ub%d_%s_%s_c%d" % (r["ub"], r["kv"], "_".join("%s%s" % kv2 for kv2 in r["env"].items()) or "def", c),
                         reps=1, depth=c - P - G, prompt=P, gen=G)
            tries.append({"ctx": c, "failure": vr["failure"], "tg": vr["tg"], "pp": vr["pp"], "vram_peak_mib": vr["vram_peak_mib"]})
            log("C %s ub=%d kv=%s env=%s ctx=%d: %s tg@depth %s" % (name, r["ub"], r["kv"], r["env"], c, vr["failure"] or "ok", vr["tg"]))
            if not vr["failure"]:
                v = dict(vr, ctx=c)
                break
            c = int(c * 0.9) // 256 * 256
        if v and not computed and v["ctx"] >= native:
            native_ok.setdefault(r["kv"], {"point": {k: r[k] for k in ("ub", "kv", "env", "pp", "tg", "vram_peak_mib")}, "verified": v, "native_ctx": native})
        if v and computed:
            pred = sl["model_mib"] + sl["compute_mib"] + unacc + (sl["context_mib_at_a"] - sl["mib_per_token"] * sl["ctx_a"]) + sl["mib_per_token"] * v["ctx"]
            v["predicted_peak_at_verified_mib"] = round(pred)
            v["computed_ctx"] = computed
            v["ctx_kind"] = "computed from the dry-run slope and the measured overhead; verified by filling %d tokens" % v["ctx"]
        elif v:
            v["ctx_kind"] = "verified by filling the context"
        C.append({"point": {k: r[k] for k in ("ub", "kv", "env", "pp", "tg", "vram_peak_mib")}, "role": r.get("_role"),
                  "slope_mib_per_token": sl["mib_per_token"], "estimated_ctx": est, "native_ctx": native, "verified": v,
                  "tries": tries, "unaccounted_mib": unacc})
    return C


# ------------------------------------------------------------------------------------------------ stage L (long check)
# Stage L sends generated retrieval prompts (opt.retrieval) to one llama-server per long-context configuration and scores
# the answers. PERFORMANCE HOLD: `measured_prefill_tps` and `duration_s` are run records stored with the result and used
# only to keep the run inside its time budget. The planner must not use them for tuning, and `long-check` never picks or
# ranks configurations by speed: every configuration of the plan is checked, in the plan's order.
def refuse_server_args(args, env=None):
    """Raise ValueError when `args` or `env` hold a llama-server option or LLAMA_ARG_* variable that gives a model tools or
    reaches out (shared list: bench.REFUSE_WORDS). Inherited variables are scrubbed by bench.run_env."""
    for a in args:
        why = bench.refused_flag(a)
        if why:
            raise ValueError(why)
    why = bench.refused_env(env)
    if why:
        raise ValueError(why)


def _cell(it, **kw):
    return dict({"id": it["id"], "task": it["task"], "length": it["target_tokens"], "depth": it["depth"], "tokens": it["tokens"],
                 "needle_fraction": it["needle_fraction"]}, **kw)


def stage_l(srv, cfg, ctx, min_ctx, budget_s=None, pool=None, extra=None, t_start=None):
    """The retrieval grid on a ready server (`srv.post`, `srv.url`, `srv.alive`): per (length, task, depth) one greedy request,
    thinking off by the request recipe, score of `message.content` only. Lengths: min_ctx doubling up to `ctx` (retrieval.lengths).
    Budget: an item starts only while elapsed + (its tokens / the last measured prefill rate) x (1 + retrieval_budget_margin)
    fits `budget_s` (None = no limit); the rest are `skipped`, not failed. Returns the grid dict (see the module comment above
    for how its speed fields may be used)."""
    from . import kvbias, retrieval
    t0 = t_start if t_start is not None else time.time()   # the server's load time counts against the budget
    margin = float(cfg.get("retrieval_budget_margin", 0.5))
    timeout = int(cfg.get("retrieval_request_timeout_s", 3600))
    extra = dict(extra if extra is not None else kvbias.request_extra(cfg), cache_prompt=False)   # every prefill is a full one
    # the template overhead is measured with the request's own template fields (a thinking-off template can add a block)
    tok = retrieval.Counter(retrieval.ServerTokenizer(srv.url(""), template_extra={k: v for k, v in extra.items() if k != "cache_prompt"}))
    lens = retrieval.lengths(min_ctx, ctx, cfg=cfg, tok=tok.tok)
    seed, max_tokens = int(cfg.get("retrieval_seed", 1)), int(cfg.get("retrieval_max_tokens", 64))
    cells, rate, failure, exhausted = [], None, None, False
    answered = thinking = 0
    for n in lens:
        for task in cfg.get("retrieval_tasks") or retrieval.DEFAULTS["retrieval_tasks"]:
            for d in cfg.get("retrieval_depths") or retrieval.DEFAULTS["retrieval_depths"]:
                stub = {"id": "%s-%d-d%g" % (task, n, d), "task": task, "target_tokens": n, "depth": d, "tokens": None,
                        "needle_fraction": None}
                if failure:
                    cells.append(_cell(stub, **{"pass": None, "skipped": failure}))
                    continue
                elapsed = time.time() - t0
                est = n / rate if rate else 0.0
                if budget_s is not None and (exhausted or elapsed + est * (1 + margin) > budget_s):
                    exhausted = True
                    cells.append(_cell(stub, **{"pass": None, "skipped": "budget"}))
                    continue
                try:
                    it = retrieval.build_item(tok, task, d, n, cfg, pool)
                except (ValueError, retrieval.TokenizerError) as e:
                    cells.append(_cell(stub, **{"pass": None, "error": "item: %s" % e}))   # not run: neither pass nor fail
                    continue
                try:
                    r = _chat(srv, [{"role": "user", "content": it["prompt"]}], max_tokens, extra, "greedy", seed, timeout)
                except Exception as e:  # noqa: BLE001
                    cells.append(_cell(it, **{"pass": False, "error": str(e)[:300]}))
                    if not srv.alive() or srv.wait_exit():
                        failure = "server died"
                    continue
                msg = ((r.get("choices") or [{}])[0].get("message") or {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                t = r.get("timings") or {}
                sc = retrieval.score(it, content)
                answered += 1
                thinking += 1 if reasoning.strip() else 0
                if t.get("prompt_per_second"):
                    rate = float(t["prompt_per_second"])
                cells.append(_cell(it, **{"pass": sc["passed"], "fraction": sc["fraction"], "found": sc["found"],
                                          "wrong_needle": sc["wrong_needle"], "answer": content[:200], "reasoning_chars": len(reasoning),
                                          "finish": (r.get("choices") or [{}])[0].get("finish_reason"), "prompt_n": t.get("prompt_n"),
                                          "prompt_tps": t.get("prompt_per_second"), "wall_s": round(r.get("_wall_s") or 0, 1)}))
    ran = [c for c in cells if c["pass"] is not None]
    errored = [c for c in cells if c["pass"] is None and c.get("error")]
    done = [c for c in ran if c.get("prompt_tps") and c.get("prompt_n")]
    longest = max(done, key=lambda c: c["prompt_n"], default=None)
    rows = [{"task": c["task"], "target_tokens": c["length"], "passed": bool(c["pass"])} for c in ran + errored]   # an error is not a pass
    return {"cells": cells, "n_items": len(cells), "n_run": len(ran), "n_errors": len(errored), "duration_s": round(time.time() - t0, 1),
            "measured_prefill_tps": longest["prompt_tps"] if longest else None, "budget_s": budget_s, "budget_margin": margin,
            "budget_exhausted": exhausted, "lengths": lens, "ctx": ctx, "min_ctx": min_ctx,
            "verdict": retrieval.verdict(rows, cfg) if rows and not exhausted and not failure else None,
            "verdict_note": ("%d item(s) could not be built: their cells say pass null (not run), and the verdict counts them as "
                             "failed at their length (conservative)" % len(errored)) if errored else None,
            "recipe": {"extra": extra, "sampling": "greedy", "max_tokens": max_tokens, "seed": seed},
            "thinking_off_ok": thinking == 0, "failure": failure}


def run_long_check(bin_dir, model, args, env, cfg, ctx, min_ctx, port, logp, name, out_path, budget_s=None, pool=None, plan_info=None):
    """One server for one configuration (the preset's arguments plus YaRN flags), stage L on it, the grid JSON at `out_path`
    and one store event with the raw (truncated) answers. Never passes tools, agent, MCP or connect options. `plan_info`: what
    the grid and the store event also carry about the plan (ram_budget_stale, ram_budget_warning, arg_sources, coverage)."""
    plan_info = dict(plan_info or {})
    from . import store
    refuse_server_args(args, env)
    t0 = time.time()
    with bench.Server(bin_dir, ["-m", model] + [str(a) for a in args], env=env, port=port, log_path=logp) as srv:
        if srv.ready(timeout=int(cfg.get("retrieval_ready_s", 900))):
            grid = stage_l(srv, cfg, ctx, min_ctx, budget_s=budget_s, pool=pool, t_start=t0)
        else:
            grid = {"cells": [], "n_items": 0, "duration_s": round(time.time() - t0, 1), "measured_prefill_tps": None,
                    "budget_s": budget_s, "budget_margin": float(cfg.get("retrieval_budget_margin", 0.5)), "verdict": None,
                    "failure": srv.failure, "log_tail": srv.log_tail(2000), "ctx": ctx, "min_ctx": min_ctx}
        grid["vram_peak_mib"] = srv.vs.peak() if srv.vs else None
    grid.update({"config": name, "args": [str(a) for a in args], "env": env, "model": os.path.basename(model), "log_path": logp})
    grid.update(plan_info)
    write_json(out_path, grid)
    ok = grid.get("failure") is None and bool(grid["cells"])
    store.event(None, bin_dir, model, ["-m", model] + [str(a) for a in args], env,
                dict({"tool": "llama-server", "test": "long-check", "config": name, "ctx": ctx, "kind": "long_check",
                      "seed": cfg.get("retrieval_seed"), "sampling": "greedy"}, **plan_info),
                {"grid": out_path, "cells": grid["cells"], "verdict": grid.get("verdict"), "duration_s": grid["duration_s"],
                 "measured_prefill_tps": grid["measured_prefill_tps"], "n_items": grid["n_items"],
                 "budget_margin": grid["budget_margin"], "thinking_off_ok": grid.get("thinking_off_ok")},
                {"vram_peak_mib": grid.get("vram_peak_mib")}, ok=ok, failure=grid.get("failure"), log_path=logp)
    return grid


def long_check_ub(rec, ctx, kv, bin_dir=None):
    """(ubatch, env, source) of a long-check server for a configuration without a planned ubatch (an older plan): a stage-C
    point of the model's record that verified `ctx` with the KV type (the most room first, then the smaller ubatch), else any
    point of that KV type, else the smallest stage-A ubatch, else the build's default (probe.bench_default); (None, {}, why)
    when none is known. Not a speed pick: the check must not rank by speed."""
    held = [(p, v) for p, v in ((cc["point"], (cc.get("verified") or {}).get("ctx") or 0) for cc in (rec.get("stages") or {}).get("C", [])
                                if cc.get("verified")) if p.get("kv") == kv]
    ok = [(p, v) for p, v in held if v >= ctx] or held
    if ok:
        p = sorted(ok, key=lambda x: (-x[1], int(x[0]["ub"])))[0][0]
        return int(p["ub"]), dict(p.get("env") or {}), "stage C point (kv %s)" % kv
    ubs = [int(p["ub"]) for p in (rec.get("stages") or {}).get("A", []) if not p.get("failure") and p.get("ub")]
    if ubs:
        return min(ubs), {}, "smallest stage-A ubatch"
    d = probe.bench_default(bin_dir, "-ub") if bin_dir else None
    return (int(d), {}, "fallback: the build's default -ub") if d else (None, {}, "no ubatch known (no plan ubatch, no stage C/A point, no build default)")


def long_check_env(rec, ub, kv):
    """(env, source) for a planned ubatch: the env of a stage-C point with that ubatch (the same KV type first), else of a stage-A
    point with it, else none. The plan's dry projections ran without env; a point's env (e.g. a kernel switch that the tuning
    needed at that ubatch) keeps the server as tuned."""
    st = rec.get("stages") or {}
    pts = [cc.get("point") or {} for cc in st.get("C", [])]
    for cand, src in (([p for p in pts if p.get("kv") == kv], "stage C point (kv %s)" % kv), (pts, "stage C point"),
                      (st.get("A", []), "stage A point")):
        p = next((p for p in cand if str(p.get("ub")) == str(ub) and not p.get("failure")), None)
        if p is not None:
            return dict(p.get("env") or {}), src
    return {}, "none (no tuned point at ub %s)" % ub


def _strip(args, flags):
    """args without the given flags and their values."""
    a, out, i = [str(x) for x in args], [], 0
    while i < len(a):
        if a[i] in flags:
            i += 2
            continue
        out.append(a[i])
        i += 1
    return out


def long_check_args(s, t, rec, c, bin_dir, threads):
    """(llama-server arguments, env, skip reason, sources) of one planned configuration. The plan's `base_args` (placement,
    -fa, -ub of the KV-slope dry runs, also what verified the configuration) are used as they are; a configuration of an older
    plan falls back to the record's placement and long_check_ub. `sources` records where each choice came from (fallbacks)."""
    from . import kvslope
    from .flow import server_placement
    flags = [str(x) for x in c["flags"]]
    if "<bias file>" in flags:
        bias = kvslope.find_bias(s.work, bin_dir, t["path"])
        if not bias:
            return None, None, "needs a KV bias that kv-bias has not made for this build", {}
        flags = [bias if x == "<bias file>" else x for x in flags]
    kv = c["kv"].split("/")[0]
    src = {}
    if c.get("base_args") and c.get("ub"):
        ub = int(c["ub"])
        base = _strip(c["base_args"], ("-b", "--batch-size", "-t", "--threads", "-c", "--ctx-size"))
        env, src["env"] = long_check_env(rec, ub, kv)
        src["ub"], src["placement"] = "plan (the KV-slope dry runs' -ub)", "plan base_args"
    else:
        ub, env, src["ub"] = long_check_ub(rec, c["ctx"], kv, bin_dir)
        if ub is None:
            return None, None, src["ub"], src
        ngl = (rec.get("placement") or {}).get("args")
        src["placement"] = "run-tuning record"
        if not ngl:
            d = probe.bench_default(bin_dir, "-ngl")
            if d is None:
                return None, None, "no placement: no plan base_args, no record placement, no build default -ngl", src
            ngl, src["placement"] = ["-ngl", d], "fallback: the build's default -ngl"
        base = list(ngl) + ["-fa", "on", "-ub", ub]
    bd = s.cfg.get("long_check_batch") or probe.bench_default(bin_dir, "-b")
    src["batch"] = "config long_check_batch" if s.cfg.get("long_check_batch") else ("the build's default -b" if bd else "= ubatch (no default known)")
    args = server_placement(base) + ["-t", threads, "-b", max(ub, int(bd or ub))] + flags + [
        "-c", c["ctx"], "-np", 1, "--no-webui", "--fit", "off"]
    return [str(a) for a in args], env, None, src


def step_long_check(s, targets, bin_dir=None, names=None, budget_s=None, out_dir=None, run_args=(), port=None):
    """optimize.py long-check: for each target, the long-context plan (flow.context_plan) and stage L on each configuration
    in the plan's order (`names` limits it to those configurations). A configuration whose FA pair this build (`bin_dir`) does
    not compile (coverage not 'compiled') is skipped ({"skipped": "needs build coverage"}) unless `names` names it. A stale RAM
    budget is logged and copied into each grid and store event. `budget_s` (else config retrieval_budget_s) covers the whole
    step. Returns {target: {config name: grid summary or {"skipped": reason}}}. A real run needs the GPU lock."""
    from . import flow, longctx, modelsflow
    from .common import read_json
    bin_dir = bin_dir or s.cfg.get("check_bin_dir") or modelsflow._bin(s)
    refuse_server_args(run_args)
    names = set(names or ())
    budget_s = budget_s if budget_s is not None else s.cfg.get("retrieval_budget_s")
    prof = s.profile() or {}
    th = probe.threads_rule(prof)[0] if prof else os.cpu_count()
    port = int(port if port is not None else s.cfg.get("server_port", 18089))
    plans = []
    for t in targets:
        rec = read_json((s.state.get("runtune") or {}).get(t["name"], "")) or \
            read_json(os.path.join(s.work, "runtune", t["name"], "runtune.json")) or {}
        plans.append((t, rec, flow.context_plan(s, t["name"], t["facts"], rec, path=t["path"])))
    unknown = names - {c["name"] for _, _, p in plans for c in p.get("configs") or []}
    if unknown:
        raise ValueError("unknown configuration name(s) %s (the plan has: %s)" % (
            ", ".join(sorted(unknown)), ", ".join(c["name"] for _, _, p in plans for c in p.get("configs") or []) or "none"))
    t0 = time.time()
    out = {}
    fa = flow.build_fa_caps(bin_dir) if any(p.get("configs") for _, _, p in plans) else {}
    for t, rec, plan in plans:
        res = out.setdefault(t["name"], {})
        if plan.get("error"):
            res["plan"] = {"error": plan["error"]}
            continue
        info = {"ram_budget_stale": bool(plan.get("ram_budget_stale")), "ram_budget_warning": plan.get("ram_budget_warning")}
        if info["ram_budget_stale"]:
            log("long-check %s WARNING: %s" % (t["name"], info["ram_budget_warning"]))
            res["ram_budget_stale"], res["ram_budget_warning"] = True, info["ram_budget_warning"]
        mc = config.min_ctx(s.cfg, t["name"])
        for c in plan["configs"]:
            if names and c["name"] not in names:
                continue
            ck, cv = c["kv"].split("/")
            cov = longctx.pair_coverage(ck, cv, fa)
            if cov != "compiled" and c["name"] not in names:      # a configuration named on the command line runs anyway
                res[c["name"]] = {"skipped": "needs build coverage", "coverage": cov}
                continue
            args, env, why, src = long_check_args(s, t, rec, c, bin_dir, rec.get("threads") or th)
            if why:
                res[c["name"]] = {"skipped": why}
                continue
            left = None if budget_s is None else max(0.0, budget_s - (time.time() - t0))
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", c["name"])
            od = out_dir or os.path.join(s.work, "longcheck", t["name"])
            g = run_long_check(bin_dir, t["path"], list(args) + [str(a) for a in run_args], env, s.cfg, c["ctx"], mc, port,
                               os.path.join(s.work, "logs", "longcheck", "%s_%s.log" % (t["name"], safe)), c["name"],
                               os.path.join(od, safe + ".json"), budget_s=left,
                               plan_info=dict(info, arg_sources=src, coverage=cov, plan_verified=c.get("verified")))
            res[c["name"]] = {k: g.get(k) for k in ("verdict", "n_items", "duration_s", "measured_prefill_tps", "failure", "thinking_off_ok",
                                                    "ram_budget_stale", "arg_sources")}
    return out
