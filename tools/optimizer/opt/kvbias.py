"""KV bias (per-channel K mean) for the Prism `--kv-mean-center` option: the calibration corpus, the llama-kv-mean-center
runner, the bias cache and the store event (the `kv-bias` step).

1. Corpus: the model's own greedy chat output on the tool's prompt set (prompts/prompts.json, or config
   kvbias_prompt_set), thinking off through the request recipe (config kvbias_request_extra: the default
   chat_template_kwargs.enable_thinking=false; a model that honours `reasoning_effort: none` instead gets that), about
   config kvbias_tokens tokens in total. Only the answer text counts, never a reasoning trace. A response, and the
   corpus as a whole, whose gzip compression ratio is above config kvbias_max_gzip_ratio (make-calib-corpus.sh uses
   4.0) is degenerate (repetition) and rejected.
2. Runner: `llama-kv-mean-center -m <model> -f <corpus> -o <bias> <flags>`; the flags default to the rotation-relevant
   ones the presets use (config kvbias_flags: -ctk q4_0 -fa on) and the environment is the preset's (config
   kvbias_env, e.g. LLAMA_ATTN_ROT_DISABLE). The tool records kv_mean_center.k_rot in the file and the loader refuses a
   mismatch, so the calibration run must use the serving flags.
3. Cache: <work>/kvbias/<model sha8>/<build id8>/{corpus.txt, kv-mean-center.gguf, kv-bias.json}. The JSON holds the
   corpus sha256, flags, env, build id, model sha256 and token budget; the bias is rebuilt when any of them changes.
   Never committed.
4. Store: an event record, workload.kind = kv_bias, with the run's log path.
"""
import gzip
import json
import os
import re

from . import bench, store
from .common import TOOL_DIR, is_sha256, log, read_json, sha256_file, write_json, file_sha256_cached

BIAS_NAME = "kv-mean-center.gguf"
META_NAME = "kv-bias.json"
CORPUS_NAME = "corpus.txt"
MIN_CHECK_BYTES = 400   # a shorter response has no meaningful compression ratio


def gzip_ratio(text):
    raw = text.encode("utf-8", "replace")
    if not raw:
        return 0.0
    return len(raw) / max(1, len(gzip.compress(raw, 9)))


def degenerate(text, max_ratio):
    """Repetitive text compresses far better than prose (natural prose lands at 2-3)."""
    return len(text.encode("utf-8", "replace")) >= MIN_CHECK_BYTES and gzip_ratio(text) > max_ratio


def load_prompts(cfg):
    """The tool's prompts without the generated long document (a calibration response is the model's own short text)."""
    p = cfg.get("kvbias_prompt_set") or cfg.get("prompt_set") or os.path.join(TOOL_DIR, "prompts", "prompts.json")
    with open(p) as f:
        return [q for q in json.load(f)["prompts"] if not q.get("generate_long_document")]


def request_extra(cfg):
    extra = cfg.get("kvbias_request_extra")
    return json.loads(json.dumps(extra)) if extra else {"chat_template_kwargs": {"enable_thinking": False}}


def build_corpus(chat, prompts, total_tokens, max_ratio, extra=None):
    """chat(messages, n_predict, extra) -> {"text", "tokens"} (greedy). Returns (corpus text, info). Responses that are
    empty (a model that put everything into its reasoning) or degenerate are dropped; info has the reasons."""
    per = max(16, -(-int(total_tokens) // max(1, len(prompts))))
    parts, info = [], {"per_prompt_tokens": per, "used": [], "dropped": {}, "tokens": 0}
    for p in prompts:
        r = chat(p["messages"], per, extra) or {}
        text = (r.get("text") or "").strip()
        if not text:
            info["dropped"][p["id"]] = "no answer text"
        elif degenerate(text, max_ratio):
            info["dropped"][p["id"]] = "degenerate (gzip ratio %.2f > %s)" % (gzip_ratio(text), max_ratio)
        else:
            parts.append(text)
            info["used"].append(p["id"])
            info["tokens"] += int(r.get("tokens") or 0)
    corpus = "\n\n".join(parts) + "\n" if parts else ""
    info["bytes"] = len(corpus.encode("utf-8", "replace"))
    info["gzip_ratio"] = round(gzip_ratio(corpus), 2) if corpus else None
    if not parts:
        info["failure"] = "no usable response"
    elif degenerate(corpus, max_ratio):
        info["failure"] = "corpus degenerate (gzip ratio %.2f > %s)" % (gzip_ratio(corpus), max_ratio)
    elif info["tokens"] < int(total_tokens) // 2:
        info["failure"] = "corpus too small (%d of %d tokens)" % (info["tokens"], int(total_tokens))
    return corpus, info


def generate_corpus(bin_dir, model, args, cfg, log_path, port=None):
    """Start one llama-server, run the prompts greedy with thinking off. (corpus, info)."""
    from .runtune import _chat
    prompts = load_prompts(cfg)
    extra = request_extra(cfg)
    with bench.Server(bin_dir, ["-m", model] + [str(a) for a in args], port=port or cfg.get("server_port", 18089),
                      log_path=log_path) as srv:
        if not srv.ready(timeout=cfg.get("kvbias_ready_s", 900)):
            return "", {"failure": "server: %s" % srv.failure, "log_tail": srv.log_tail(1500)}

        def chat(messages, n, ex):
            try:
                r = _chat(srv, messages, n, ex, "greedy", cfg.get("probe_seed", 1), cfg.get("probe_timeout_s", 3600))
            except Exception as e:  # noqa: BLE001
                log("kv-bias: request failed: %s" % e)
                return {}
            m = ((r.get("choices") or [{}])[0].get("message") or {})
            return {"text": m.get("content") or "", "tokens": (r.get("usage") or {}).get("completion_tokens")}
        return build_corpus(chat, prompts, cfg.get("kvbias_tokens", 4096), cfg.get("kvbias_max_gzip_ratio", 4.0), extra)


def tool_flags(cfg, threads=None):
    flags = [str(x) for x in (cfg.get("kvbias_flags") or ["-ctk", "q4_0", "-fa", "on"])]
    if threads and "-t" not in flags and "--threads" not in flags:
        flags += ["-t", str(threads)]
    return flags


def build_tag(bin_dir):
    """First 8 hex digits identifying the build: the commit, else the tool binary's hash."""
    b = store.build_id(bin_dir) or {}
    commit = b.get("commit")
    tag = commit[:8] if commit else sha256_file(os.path.join(bin_dir, "llama-kv-mean-center"))[:8]
    if not re.fullmatch(r"[0-9a-f]{8}", tag):
        raise ValueError("kv-bias: malformed build id %r (want 8 hex digits)" % tag)
    return tag


def cache_dir(work, model_sha, build8):
    """<work>/kvbias/<model sha8>/<build id8>; refuses anything that is not hex or would leave <work>/kvbias."""
    if not is_sha256(model_sha) or not re.fullmatch(r"[0-9a-f]{8}", str(build8)):
        raise ValueError("kv-bias: malformed model sha256 or build id")
    root = os.path.realpath(os.path.join(work, "kvbias"))
    d = os.path.join(root, model_sha[:8], build8)
    if os.path.commonpath([root, os.path.realpath(d)]) != root:
        raise ValueError("kv-bias: cache path leaves %s" % root)
    return d


def expected_meta(model_sha, build8, flags, env, tokens):
    return {"model_sha256": model_sha, "build_id8": build8, "flags": list(flags), "env": dict(env or {}), "tokens": int(tokens)}


def cached(d, want):
    """The bias path when the cache in d matches `want` and the corpus still has the recorded hash, else None."""
    meta = read_json(os.path.join(d, META_NAME))
    bias, corpus = os.path.join(d, BIAS_NAME), os.path.join(d, CORPUS_NAME)
    if not (meta and os.path.exists(bias) and os.path.exists(corpus)):
        return None
    if any(meta.get(k) != v for k, v in want.items()):
        return None
    return bias if sha256_file(corpus) == meta.get("corpus_sha256") else None


def run_tool(bin_dir, model, corpus, out, flags, env, log_path, timeout):
    cmd = [os.path.join(bin_dir, "llama-kv-mean-center"), "-m", model, "-f", corpus, "-o", out] + list(flags)
    return bench.run_measured(cmd, env=env, timeout=timeout, log_path=log_path)


def ensure(work, cfg, bin_dir, model, server_args=(), threads=None, log_dir=None, force=False):
    """The bias for (model, build, flags): from the cache, else generated. Returns a result dict: ok, bias, cache_dir,
    reused, corpus_sha256, flags, failure."""
    d_logs = log_dir or os.path.join(work, "kvbias", "logs")
    msha = file_sha256_cached(model, work)
    b8 = build_tag(bin_dir)
    flags, env = tool_flags(cfg, threads), dict(cfg.get("kvbias_env") or {})
    want = expected_meta(msha, b8, flags, env, cfg.get("kvbias_tokens", 4096))
    d = cache_dir(work, msha, b8)
    res = {"ok": False, "cache_dir": d, "flags": flags, "env": env, "model_sha256": msha, "build_id8": b8}
    hit = None if force else cached(d, want)
    if hit:
        meta = read_json(os.path.join(d, META_NAME))
        res.update(ok=True, reused=True, bias=hit, corpus_sha256=meta.get("corpus_sha256"), log_path=meta.get("log_path"))
        return res
    os.makedirs(d, exist_ok=True)
    corpus_path = os.path.join(d, CORPUS_NAME)
    tag = "%s-%s" % (msha[:8], b8)
    corpus, info = generate_corpus(bin_dir, model, list(server_args) + (["-t", str(threads)] if threads else []), cfg,
                                   os.path.join(d_logs, "corpus-%s.log" % tag))
    res["corpus"] = info
    if info.get("failure"):
        res["failure"] = "corpus: " + info["failure"]
        return res
    with open(corpus_path, "w") as f:
        f.write(corpus)
    csha = sha256_file(corpus_path)
    log_path = os.path.join(d_logs, "kv-mean-center-%s.log" % tag)
    out = os.path.join(d, BIAS_NAME + ".tmp")
    r = run_tool(bin_dir, model, corpus_path, out, flags, env, log_path, cfg.get("kvbias_timeout_s", 7200))
    res.update(log_path=log_path, corpus_sha256=csha, seconds=r.get("seconds"), reused=False)
    if r["rc"] != 0 or not os.path.exists(out):
        res["failure"] = "llama-kv-mean-center: %s" % (r.get("failure") or "no output file")
        if os.path.exists(out):
            os.remove(out)
        return res
    os.replace(out, os.path.join(d, BIAS_NAME))
    write_json(os.path.join(d, META_NAME), dict(want, corpus_sha256=csha, corpus_bytes=info.get("bytes"),
                                                corpus_tokens=info.get("tokens"), log_path=log_path))
    res.update(ok=True, bias=os.path.join(d, BIAS_NAME))
    return res


def record(bin_dir, model, res, tag=None):
    """The store event for one bias run (a reused bias adds none)."""
    if res.get("reused") or not store.enabled():
        return None
    results = {"ok": res["ok"], "corpus_sha256": res.get("corpus_sha256"), "seconds": res.get("seconds"),
               "bias_file": res.get("bias") and "%s/%s/%s" % (res["model_sha256"][:8], res["build_id8"], BIAS_NAME),
               "corpus": {k: (res.get("corpus") or {}).get(k) for k in ("bytes", "tokens", "gzip_ratio", "used", "dropped")}}
    workload = {"kind": "kv_bias", "tool": "llama-kv-mean-center", "model_sha256": res["model_sha256"], "build_id8": res["build_id8"]}
    return store.event(None, bin_dir, model, ["-m", model] + res["flags"], res["env"], workload, results,
                       ok=res["ok"], failure=res.get("failure"), log_path=res.get("log_path"), tag=tag)


def step_kv_bias(s, targets, bin_dir=None, server_args=None, force=False):
    """optimize.py kv-bias: one bias per target model. Returns {target name: result}; recorded in session state."""
    from . import modelsflow, probe
    bin_dir = bin_dir or s.cfg.get("check_bin_dir") or modelsflow._bin(s)
    if not os.path.exists(os.path.join(bin_dir, "llama-kv-mean-center")):
        raise SystemExit("kv-bias: no llama-kv-mean-center in %s (build the tools, or pass --bin-dir)" % bin_dir)
    threads = None
    prof = s.profile()
    if prof:
        threads = probe.threads_rule(prof)[0]
    out = {}
    for t in targets:
        log("kv-bias %s" % t["name"])
        sa = server_args if server_args is not None else s.cfg.get("kvbias_server_args") or []
        res = ensure(s.work, s.cfg, bin_dir, t["path"], sa, threads, force=force)
        record(bin_dir, t["path"], res, tag="kv-bias")
        log("kv-bias %s: %s" % (t["name"], res.get("bias") if res["ok"] else "FAILED " + str(res.get("failure"))))
        out[t["name"]] = {k: v for k, v in res.items() if k != "corpus"}
    s.state.setdefault("kvbias", {}).update(out)
    s.save()
    return out
