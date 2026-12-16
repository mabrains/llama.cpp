"""Short-context KL divergence of a run option against a reference (the `kld` step; the single KLD implementation).

1. Corpus: the model's own greedy answers on the seed prompts (opt.kvbias.generate_corpus, thinking off), config
   kld_tokens tokens, hashed (sha256). In-distribution, licence-free; never an evaluation dataset. `--corpus FILE`
   uses a given text instead. Cached in <work>/kld/<model sha8>/<build id8>/.
2. Reference: `llama-perplexity -m M -f corpus -c kld_ctx --kl-divergence-base BASE` with the precise KV (config
   kld_ref_args, default f16/f16), no YaRN, fixed ubatch and `LLAMA_EXT_MODEL_TUNE=0`, which switches off only the model
   tune-table lookup (the other extensions have their own switches, e.g. LLAMA_EXT_ZERO_COPY, and are off unless set).
   Every run gets a scrubbed environment: no inherited LLAMA_ARG_*, LLAMA_EXT_* or GGML_* variable, only what the step
   sets itself (the effective ones and the scrubbed names are in each run's log and in out["env_effective"]). The
   common args (--common-args) may not set what the reference pins (COMMON_REFUSED: KV types and every flag of
   kld_ref_args, rope/YaRN, the KV bias, the extension load mode zero-copy, the step's own -m/-f/-c/--chunks/-ub and KLD
   flags): such a flag is refused, not silently overridden.
3. Candidate: the same command with `--kl-divergence` plus the candidate's flags and environment.
4. Noise floor: the reference flags again with another ubatch (config kld_noise_variants), compared with the same
   base. MMQ's stream-k split changes the last bits, so this is the run-to-run noise. A candidate counts as lossless
   when its mean KLD is within the noise: kld_mean <= noise mean + 2 * sqrt(err_c^2 + err_n^2).
5. The base logits file is sized first (about 2 bytes per vocabulary entry per token) and refused when the disk
   floor would be crossed; it is deleted after the runs, also on failure, unless a base dir is given (config
   kld_base_dir / --base-dir): then it is kept there as <model sha8>-<build commit8>-<corpus sha8>-<flags hash>.bin
   (+ .json with the reference ppl) and reused by a later run with the same key. kld_reference_only /
   --reference-only stops after the reference run (its perplexity is in out["reference"]["ppl"]).
6. Parser: llama-perplexity's summary (tools/fixtures/llama_perplexity_kld_sample.log in the eval repo): mean, 99.9%,
   99%, median, max KLD, same-top-p, PPL pair, and the per-chunk table (running values).
7. Store: one event per run, workload.kind = kld, role reference | noise | candidate, corpus sha256, flags.
"""
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import tempfile

from . import bench, kvbias, store
from .common import file_sha256_cached, log, read_json, sha256_file, write_json

NUM = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
CHUNK_RE = re.compile(r"^\s*(\d+)\s+" + NUM + r"\s*±\s*" + NUM + r"\s+" + NUM + r"\s*±\s*" + NUM + r"\s+" + NUM + r"\s*±\s*" + NUM
                      + r"\s+" + NUM + r"\s*±\s*" + NUM + r"\s*%\s+" + NUM + r"\s*±\s*" + NUM + r"\s*%\s*$", re.M)
PCTL = {"99.9": "p999", "99.0": "p99", "95.0": "p95", "90.0": "p90"}
BYTES_PER_VOCAB = 2          # llama-perplexity stores one uint16 per vocabulary entry per token
BASE_SLACK = 1.25


class ParseError(ValueError):
    pass


PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*" + NUM + r"(?:\s*\+/-\s*" + NUM + ")?")


def parse_ppl(text):
    """(ppl, ppl_err) from llama-perplexity's `Final estimate: PPL = x +/- y` line (printed also with
    --kl-divergence-base, after a log prefix); (None, None) when it is missing."""
    ms = PPL_RE.findall(text or "")
    if not ms:
        return None, None
    ppl, err = ms[-1]
    return float(ppl), float(err) if err else None


def _one(rx, text, what):
    m = re.search(rx, text, re.M)
    if not m:
        raise ParseError("llama-perplexity output has no %s" % what)
    return m


def parse(text):
    """llama-perplexity --kl-divergence output -> dict. Raises ParseError when the summary is missing."""
    mean = re.search(r"^Mean\s+KLD:\s*" + NUM + r"(?:\s*±\s*" + NUM + ")?", text, re.M)
    if not mean:
        raise ParseError("llama-perplexity output has no 'Mean KLD' line")
    out = {"kld_mean": float(mean.group(1)), "kld_mean_err": float(mean.group(2)) if mean.group(2) else None}
    out["kld_max"] = float(_one(r"^Maximum\s+KLD:\s*" + NUM, text, "'Maximum KLD' line").group(1))
    out["kld_min"] = float(_one(r"^Minimum\s+KLD:\s*" + NUM, text, "'Minimum KLD' line").group(1))
    med = re.search(r"^Median\s+KLD:\s*" + NUM, text, re.M)
    out["kld_median"] = float(med.group(1)) if med else None
    for pc, key in PCTL.items():
        m = re.search(r"^" + re.escape(pc) + r"%\s+KLD:\s*" + NUM, text, re.M)
        out["kld_" + key] = float(m.group(1)) if m else None
    if out["kld_p999"] is None:
        raise ParseError("llama-perplexity output has no '99.9%   KLD' line")
    tp = _one(r"^Same top p:\s*" + NUM + r"(?:\s*±\s*" + NUM + r")?\s*%", text, "'Same top p' line")
    out["same_top_p"] = float(tp.group(1))
    out["same_top_p_err"] = float(tp.group(2)) if tp.group(2) else None
    for key, rx in (("ppl_q", r"^Mean PPL\(Q\)\s*:\s*" + NUM), ("ppl_base", r"^Mean PPL\(base\)\s*:\s*" + NUM)):
        m = re.search(rx, text, re.M)
        out[key] = float(m.group(1)) if m else None
    chunks = []
    for m in CHUNK_RE.finditer(text):
        g = m.groups()
        chunks.append({"chunk": int(g[0]), "ppl": float(g[1]), "kld": float(g[5]), "kld_err": float(g[6]),
                       "same_top_p": float(g[9])})
    out["chunks"] = chunks
    for v in (out["kld_mean"], out["kld_max"], out["kld_p999"]):
        if not math.isfinite(v):
            raise ParseError("non-finite KLD in llama-perplexity output")
    return out


# inherited variables no KLD run takes from the caller's environment (bench.run_env scrub prefixes)
ENV_SCRUB = ("LLAMA_ARG_", "LLAMA_EXT_", "GGML_")
# flags --common-args may not carry: what the reference pins (precise KV, no YaRN, no KV bias, the upstream load path) and
# the step's own arguments. Aliases from common/arg.cpp. Any flag named in kld_ref_args is refused too.
COMMON_REFUSED = frozenset((
    "-ctk", "--cache-type-k", "-ctv", "--cache-type-v", "--kv-mean-center",
    "--rope-scaling", "--rope-scale", "--rope-freq-base", "--rope-freq-scale",
    "--yarn-orig-ctx", "--yarn-ext-factor", "--yarn-attn-factor", "--yarn-beta-slow", "--yarn-beta-fast",
    "-m", "--model", "-f", "--file", "-c", "--ctx-size", "--chunks", "-ub", "--ubatch-size",
    "--kl-divergence", "--kl-divergence-base"))
LOAD_MODE_FLAGS = ("-lm", "--load-mode")
LOAD_MODE_EXT = ("zero-copy",)      # load modes of this tree's extensions (an upstream mode does not change the logits)


def refuse_common_args(common, ref_args=()):
    """Raise SystemExit when the common args would change the reference: a flag of COMMON_REFUSED or of `ref_args`
    (also in --flag=value form), or an extension load mode."""
    a = [str(x) for x in common]
    pinned = COMMON_REFUSED | {str(x).split("=", 1)[0] for x in ref_args if str(x).startswith("-")}
    for i, x in enumerate(a):
        name, _, val = x.partition("=")
        if not name.startswith("-"):
            continue
        if name in pinned:
            raise SystemExit("kld: --common-args may not carry %s: it would change the reference (precise KV, no YaRN, the "
                             "step's own context, corpus and ubatch); pass candidate options with --candidate-args" % name)
        if name in LOAD_MODE_FLAGS:
            mode = val if val else (a[i + 1] if i + 1 < len(a) else "")
            if mode in LOAD_MODE_EXT:
                raise SystemExit("kld: --common-args may not carry %s %s: the reference runs the upstream load path; pass it "
                                 "with --candidate-args" % (name, mode))


BIT_IDENTICAL_MAX = 1e-6     # llama-perplexity prints 6 decimals: a noise run whose max KLD is below this matched the base


def bit_identical(noise):
    """True when the noise run reproduced the base to the printed precision (then it measured no noise at all)."""
    return bool(noise) and abs(noise["kld_mean"]) <= BIT_IDENTICAL_MAX and noise["kld_max"] <= BIT_IDENTICAL_MAX


def lossless(cand, noise, abs_floor=0.0):
    """True when the candidate's mean KLD is within the noise floor max(noise mean, abs_floor) + 2 * combined error;
    None without a noise measurement."""
    if not cand or not noise:
        return None
    ec, en = cand.get("kld_mean_err") or 0.0, noise.get("kld_mean_err") or 0.0
    return cand["kld_mean"] <= max(noise["kld_mean"], float(abs_floor or 0.0)) + 2 * math.hypot(ec, en)


def split_args(s):
    return shlex.split(s) if isinstance(s, str) else [str(x) for x in (s or [])]


def parse_env(items):
    env = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit("kld: --candidate-env wants NAME=VALUE, got %r" % it)
        k, v = it.split("=", 1)
        env[k] = v
    return env


def n_vocab(model):
    from . import gguf, modelinfo
    paths = gguf.shard_paths(model)
    hs = [gguf.read_local(p) for p in paths]
    h = gguf.merge_shards(hs) if len(hs) > 1 else hs[0]
    return modelinfo.facts_from_header(h).get("n_vocab")


def base_bytes_estimate(vocab, ctx, chunks):
    """Upper estimate of the base logits file."""
    return int((int(vocab) * BYTES_PER_VOCAB + 16) * int(ctx) * int(chunks) * BASE_SLACK)


def disk_ok(path, need, cfg):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    free = shutil.disk_usage(d).free
    keep = int(float(cfg.get("disk_floor_gib", 10)) * 2 ** 30)
    return free - need >= keep, free, keep


def count_chunks(tokens, ctx, chunks_cap):
    n = max(0, int(tokens) // int(ctx))
    return min(n, int(chunks_cap)) if chunks_cap and int(chunks_cap) > 0 else n


def ppl_cmd(bin_dir, model, corpus, ctx, chunks, mode_args, flags):
    cmd = [os.path.join(bin_dir, "llama-perplexity"), "-m", model, "-f", corpus, "-c", str(ctx)]
    if chunks:
        cmd += ["--chunks", str(chunks)]
    return cmd + list(mode_args) + [str(a) for a in flags]


def ubatch_of(flags, default):
    f = [str(a) for a in flags]
    for i, a in enumerate(f):
        if a in ("-ub", "--ubatch-size") and i + 1 < len(f):
            return f[i + 1]
    return str(default)


def with_ubatch(flags, ub):
    """flags with the ubatch replaced (or added)."""
    f, out, i = [str(a) for a in flags], [], 0
    while i < len(f):
        if f[i] in ("-ub", "--ubatch-size"):
            i += 2
            continue
        out.append(f[i])
        i += 1
    return out + ["-ub", str(ub)]


def build_key(bin_dir):
    """8 hex digits naming the build in the corpus cache, one per build whatever tools it has: the commit, else the hash of
    llama-perplexity (the tool every KLD run needs)."""
    commit = str((store.build_id(bin_dir) or {}).get("commit") or "").lower()[:8]
    if re.fullmatch(r"[0-9a-f]{8}", commit):
        return commit
    return sha256_file(os.path.join(bin_dir, "llama-perplexity"))[:8]


def ensure_corpus(work, cfg, bin_dir, model, server_args, threads=None, corpus_file=None):
    """(path, sha256, info). A given file is used as is; else the model's own greedy answers, cached per model and build."""
    if corpus_file:
        return os.path.abspath(corpus_file), sha256_file(corpus_file), {"given": True}
    msha = file_sha256_cached(model, work)
    d = os.path.join(work, "kld", msha[:8], build_key(bin_dir))
    kcfg = dict(cfg, kvbias_tokens=cfg.get("kld_tokens", 8192), kvbias_min_bytes=cfg.get("kld_min_bytes", 8000))
    want = {"recipe": kvbias.recipe(kcfg, kvbias.load_prompts(kcfg), server_args), "tokens": int(kcfg["kvbias_tokens"])}
    meta, path = read_json(os.path.join(d, "corpus.json")), os.path.join(d, "corpus.txt")
    if meta and os.path.exists(path) and all(meta.get(k) == v for k, v in want.items()) and sha256_file(path) == meta.get("sha256"):
        return path, meta["sha256"], {"reused": True}
    os.makedirs(d, exist_ok=True)
    args = [str(a) for a in server_args] + (["-t", str(threads)] if threads else [])
    corpus, info = kvbias.generate_corpus(bin_dir, model, args, kcfg, os.path.join(d, "logs", "corpus.log"))
    if info.get("failure"):
        raise RuntimeError("corpus: %s" % info["failure"])
    with open(path, "w") as f:
        f.write(corpus)
    sha = sha256_file(path)
    write_json(os.path.join(d, "corpus.json"), dict(want, sha256=sha, bytes=info.get("bytes"), tokens_generated=info.get("tokens")))
    return path, sha, {k: info.get(k) for k in ("bytes", "tokens", "gzip_ratio", "used", "dropped")}


def _run(cmd, env, log_path, timeout, parse_output=True):
    r = bench.run_measured(cmd, env=env, timeout=timeout, log_path=log_path, scrub=ENV_SCRUB)
    res = {"rc": r["rc"], "seconds": r["seconds"], "failure": r.get("failure"), "log_path": log_path,
           "env_effective": r.get("env_effective"), "env_scrubbed": r.get("env_scrubbed")}
    if r["rc"] == 0 and not parse_output:
        res["ppl"], res["ppl_err"] = parse_ppl((r.get("stdout") or "") + "\n" + (r.get("stderr") or ""))
    if r["rc"] == 0 and parse_output:
        try:
            res["stats"] = parse((r.get("stdout") or "") + "\n" + (r.get("stderr") or ""))
        except ParseError as e:
            res["failure"] = str(e)
    return res


def _record(bin_dir, model, role, res, cmd, env, ctx, chunks, csha, tag, extra=None):
    if not store.enabled():
        return
    st = res.get("stats") or {}
    results = {k: v for k, v in st.items() if k != "chunks"}
    results["chunk_kld"] = [c["kld"] for c in st.get("chunks", [])]
    results["seconds"] = res.get("seconds")
    if res.get("ppl") is not None:
        results["ppl"], results["ppl_err"] = res["ppl"], res.get("ppl_err")
    workload = {"kind": "kld", "tool": "llama-perplexity", "role": role, "corpus_sha256": csha, "n_ctx": ctx, "chunks": chunks,
                "reference_id": res.get("reference_id")}
    workload.update(extra or {})
    store.event(None, bin_dir, model, cmd[1:], env, workload, results, ok=res.get("failure") is None and res.get("rc") == 0,
                failure=res.get("failure"), log_path=res.get("log_path"), tag=tag)


def base_key(model_sha, build_commit, corpus_sha, ref_flags, ctx, chunks):
    """Deterministic base-file stem: model, build, corpus and the reference's flags never collide with another reference."""
    fh = hashlib.sha256(json.dumps([list(ref_flags), int(ctx), chunks], sort_keys=True).encode()).hexdigest()[:8]
    return "%s-%s-%s-%s" % (model_sha[:8], (build_commit or "unknown")[:8], corpus_sha[:8], fh)


def measure(work, cfg, bin_dir, model, candidate_args=(), candidate_env=None, common_args=(), corpus_file=None, threads=None,
            log_dir=None, tag=None, label=None, reference_only=None, base_dir_keep=None):
    """Run reference, noise and candidate. Returns the result dict (also the file `optimize.py kld --out` writes).
    tag: the quiet-check tag of the machine state (as everywhere); label: the run label in each event's workload.
    base_dir_keep (default cfg kld_base_dir): keep the base logits file there under a deterministic name and reuse it
    when it exists (out["base_reused"]); reference_only (default cfg kld_reference_only): stop after the reference."""
    if reference_only is None:
        reference_only = bool(cfg.get("kld_reference_only"))
    keep_dir = base_dir_keep or cfg.get("kld_base_dir")
    keep_dir = os.path.abspath(keep_dir) if keep_dir else None
    perp = os.path.join(bin_dir, "llama-perplexity")
    if not os.path.exists(perp):
        raise SystemExit("kld: no llama-perplexity in %s" % bin_dir)
    ctx, ub0 = int(cfg.get("kld_ctx", 512)), cfg.get("kld_ubatch", 512)
    common = [str(a) for a in common_args]
    refuse_common_args(common, split_args(cfg.get("kld_ref_args", ["-ctk", "f16", "-ctv", "f16"])))
    if threads and "-t" not in common and "--threads" not in common:
        common += ["-t", str(threads)]
    ref_flags = with_ubatch(split_args(cfg.get("kld_ref_args", ["-ctk", "f16", "-ctv", "f16"])) + common, ub0)
    cand_flags = ref_flags + [str(a) for a in candidate_args]
    ref_env = {"LLAMA_EXT_MODEL_TUNE": "0"}
    cand_env = dict(ref_env, **(candidate_env or {}))     # same tune pin as the reference unless the caller sets it
    out = {"model_file": os.path.basename(model), "flags": {"reference": ref_flags, "candidate": cand_flags},
           "env": {"reference": ref_env, "candidate": cand_env}, "env_scrub": list(ENV_SCRUB), "env_effective": {},
           "env_scrubbed": bench.scrubbed_names(ref_env, ENV_SCRUB), "n_ctx": ctx, "ok": False}
    logs = log_dir or os.path.join(work, "kld", "logs")
    stem = "%s-%d" % (os.path.basename(model)[:40], os.getpid())
    corpus, csha, cinfo = ensure_corpus(work, cfg, bin_dir, model, cfg.get("kld_server_args") or common, threads, corpus_file)
    out["corpus_sha256"], out["corpus"] = csha, cinfo
    chunks = cfg.get("kld_chunks") or None
    vocab = n_vocab(model)
    if not vocab:
        raise SystemExit("kld: the vocabulary size is not in the GGUF header; cannot size the base logits file")
    label = label or "kld:%s" % os.path.basename(model)[:40]
    os.makedirs(os.path.join(work, "kld"), exist_ok=True)
    if keep_dir:
        os.makedirs(keep_dir, exist_ok=True)
        stem_key = base_key(file_sha256_cached(model, work), (store.build_id(bin_dir) or {}).get("commit"), csha, ref_flags, ctx, chunks)
        base_dir, base = None, os.path.join(keep_dir, stem_key + ".bin")
        out["base_file"] = base
    else:
        base_dir = tempfile.mkdtemp(prefix="base-", dir=os.path.join(work, "kld"))     # fresh, so no other run's file is touched
        base = os.path.join(base_dir, "base.bin")
    meta_path = base + ".json"
    reused = bool(keep_dir) and os.path.exists(base) and os.path.getsize(base) > 0 and os.path.exists(meta_path)
    out["base_reused"] = reused
    need = base_bytes_estimate(vocab, ctx, chunks or max(1, int(cfg.get("kld_tokens", 8192)) // ctx))
    ok, free, keep = disk_ok(base, need, cfg)
    out["base_estimate_bytes"] = need
    if not ok and not reused:
        if base_dir:
            shutil.rmtree(base_dir, ignore_errors=True)
        out["failure"] = "base logits file (about %.2f GiB) would leave %.1f GiB free, floor %.1f GiB" % (
            need / 2 ** 30, (free - need) / 2 ** 30, keep / 2 ** 30)
        return out
    timeout = cfg.get("kld_timeout_s", 7200)
    try:
        ref_id = hashlib.sha256(json.dumps([csha, ref_flags, ctx, chunks], sort_keys=True).encode()).hexdigest()[:12]
        if reused:
            meta = read_json(meta_path) or {}
            out["reference"] = {"rc": 0, "seconds": 0.0, "failure": None, "log_path": meta.get("log_path"), "id": ref_id,
                                "base_bytes": os.path.getsize(base), "ubatch": ubatch_of(ref_flags, ub0),
                                "ppl": meta.get("ppl"), "ppl_err": meta.get("ppl_err"), "reused": True}
        else:
            part = base + ".part" if keep_dir else base
            rcmd = ppl_cmd(bin_dir, model, corpus, ctx, chunks, ["--kl-divergence-base", part], ref_flags)
            r = _run(rcmd, ref_env, os.path.join(logs, stem + "-reference.log"), timeout, parse_output=False)
            out["env_effective"]["reference"] = r.get("env_effective")
            out["reference"] = {"rc": r["rc"], "seconds": r["seconds"], "failure": r["failure"], "log_path": r["log_path"],
                                "base_bytes": os.path.getsize(part) if os.path.exists(part) else None,
                                "ubatch": ubatch_of(ref_flags, ub0), "id": ref_id, "ppl": r.get("ppl"), "ppl_err": r.get("ppl_err")}
            r["reference_id"] = ref_id
            _record(bin_dir, model, "reference", r, rcmd, ref_env, ctx, chunks, csha, tag, {"label": label + ":reference"})
            if r["failure"] or not os.path.exists(part):
                if keep_dir and os.path.exists(part):
                    os.remove(part)
                out["failure"] = "reference: %s" % (r["failure"] or "no base file")
                return out
            if keep_dir:
                os.replace(part, base)
                write_json(meta_path, {"ppl": r.get("ppl"), "ppl_err": r.get("ppl_err"), "log_path": r["log_path"], "ctx": ctx,
                                       "chunks": chunks, "corpus_sha256": csha, "flags": ref_flags, "env": ref_env})
        if reference_only:
            out["reference_only"] = True
            out["ok"] = True
            return out
        runs = [("candidate", cand_flags, cand_env)]
        variants = [str(u) for u in (cfg.get("kld_noise_variants") or [256]) if str(u) != ubatch_of(ref_flags, ub0)]
        if variants:
            runs.append(("noise", with_ubatch(ref_flags, variants[0]), ref_env))
        for role, flags, env in runs:
            cmd = ppl_cmd(bin_dir, model, corpus, ctx, chunks, ["--kl-divergence-base", base, "--kl-divergence"], flags)
            r = _run(cmd, env, os.path.join(logs, "%s-%s.log" % (stem, role)), timeout)
            out["env_effective"][role] = r.get("env_effective")
            r["reference_id"] = ref_id
            extra = {"noise_bit_identical": bit_identical(r["stats"])} if role == "noise" and r.get("stats") else None
            _record(bin_dir, model, role, r, cmd, env, ctx, chunks, csha, tag, dict(extra or {}, label="%s:%s" % (label, role)))
            if r["failure"]:
                out["failure"] = "%s: %s" % (role, r["failure"])
                out[role] = {"failure": r["failure"], "log_path": r["log_path"]}
                return out
            st = r["stats"]
            out[role] = {k: st[k] for k in st if k != "chunks"}
            out[role].update(chunk_kld=[c["kld"] for c in st["chunks"]], log_path=r["log_path"], seconds=r["seconds"])
            if role == "noise":
                out[role]["ubatch"] = ubatch_of(flags, ub0)
                out["noise_bit_identical"] = bit_identical(st)
        out["abs_floor"] = float(cfg.get("kld_abs_floor") or 0.0)
        out["lossless_within_noise"] = lossless(out.get("candidate"), out.get("noise"), out["abs_floor"])
        out["ok"] = True
        return out
    finally:
        if base_dir:
            shutil.rmtree(base_dir, ignore_errors=True)
            log("kld: deleted %s" % base_dir)


def step_kld(s, model, bin_dir, candidate_args=(), candidate_env=None, common_args=(), corpus_file=None, out_path=None,
             reference_only=None, base_dir=None):
    """optimize.py kld: returns the result dict; writes it to out_path."""
    from . import probe
    threads = None
    prof = s.profile()
    if prof:
        threads = probe.threads_rule(prof)[0]
    res = measure(s.work, s.cfg, bin_dir, model, candidate_args, candidate_env, common_args, corpus_file, threads,
                  reference_only=reference_only, base_dir_keep=base_dir)
    if out_path:
        write_json(out_path, res)
    s.state.setdefault("kld", {})[os.path.basename(model)] = {k: res.get(k) for k in ("ok", "failure", "corpus_sha256", "lossless_within_noise")}
    s.save()
    return res
