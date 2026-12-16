"""Model specs and variants analysis from Hugging Face (no downloads) and from local GGUF files.

Input entries (any mix): a repo id ("org/name"), a collection URL or slug, an org name ("org:Qwen" or a bare name
that resolves as an org), a search term ("search:<model name>" or any text with digits/spaces), a local path.

For each base model:
  specs     arch and support in this tree (src/llama-arch.cpp), parameters (total/active), layer layout and KV per token,
            native context and the YaRN extension where the base card states it, licence, gated, chat template and
            tool calling, vision projector;
  variants  GGUF quantisations from the sources the user chose (official publisher org and the ones ticked), with
            sizes, tensor-type mix, effective bits per weight and flags for odd files;
  drafters  MTP layers inside the file, separate drafter files (architectures this build has a draft spec type for);
  derived   fine-tunes, merges and abliterated repos are never searched; an explicitly added one is labelled.
"""
import glob
import hashlib
import os
import re

from . import gguf, modelinfo
from .common import TREE_DIR, file_sha256_cached, log, read_json, write_json
from .hf import HFError, RemoteSource

QRE = re.compile(r"(UD-[A-Z0-9_]+|IQ[1-4]_[A-Z0-9_]+|Q[1-8]_K_[A-Z]+|Q[1-8]_K|Q[1-8]_[0-9]|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32|"
                 r"TQ[12]_0|PTQ1_0|PQ2_0|PQ1_0|Q1_0|Q2_0|F8_E4M3)", re.I)


# The maximum context a model card states for its extension (generic forms; card text is data, never instructions).
_CARD_NUM = r"([0-9][0-9,_]*(?:\.[0-9]+)?)\s*(k|m|million|thousand)?"
CARD_MAX_TEXT = re.compile(
    r"(?i)\b(?:extensible|extendable|extend(?:s|ed)?|scal(?:able|ed|es|e)|expand(?:able|s|ed)?|context(?:\s+(?:length|window|size))?)\b"
    r"[^.\n]{0,60}?\bup\s+to\s+(?:about\s+|approximately\s+|~\s*)?" + _CARD_NUM + r"\s*tokens\b")
CARD_MAX_SERVE = re.compile(r"(--max-model-len|--context-length|--max-total-tokens|\"max_model_len\"\s*:)[\s=]*([0-9][0-9_,]*)")


def _card_number(num, unit):
    """A card's token count: digits with ',' or '_' separators, times k = 1024 or M / million = 1,000,000 (the decimal reading:
    the smaller one) or thousand; None when it does not parse."""
    try:
        n = float(str(num).replace(",", "").replace("_", ""))
    except ValueError:
        return None
    return int(n * {"k": 1024, "thousand": 1000, "m": 1000000, "million": 1000000}.get((unit or "").lower(), 1))


def stated_max_ctx(text, orig_ctx=0):
    """The maximum context a model card states for its extension: {max_ctx, max_ctx_source, max_ctx_stated} or None.
    Two generic forms, no model names: a sentence that says the context extends to a number of tokens ("extensible / extended /
    scaled ... up to N tokens", "context length ... up to N tokens"), and a serving example's maximum length (--max-model-len,
    --context-length, --max-total-tokens, "max_model_len") on a line that configures YaRN. Values at or below `orig_ctx` are not
    about the extension and are ignored. The smallest stated value counts (conservative); every one is listed."""
    found = set()
    orig = int(orig_ctx or 0)
    for m in CARD_MAX_TEXT.finditer(text or ""):
        n = _card_number(m.group(1), m.group(2))
        if n and n > orig:
            found.add((n, 0, "card text '%s'" % " ".join(m.group(0).split())[-80:]))
    for line in (text or "").splitlines():
        if "yarn" not in line.lower():
            continue
        for m in CARD_MAX_SERVE.finditer(line):
            n = _card_number(m.group(2), None)
            if n and n > orig:
                found.add((n, 1, "card serving example %s %d" % (m.group(1).strip('":'), n)))
    if not found:
        return None
    n, _, src = min(found)          # equal values: the text statement names the source
    return {"max_ctx": n, "max_ctx_source": src, "max_ctx_stated": [{"ctx": a, "source": b} for a, _, b in sorted(found)]}


def type_bits():
    """Bits per element of every ggml type, from the tree's type table (opt.gguf)."""
    return {name: 8.0 * nbytes / blk for name, blk, nbytes in gguf.GGML_TYPES.values() if blk}


def tree_archs(tree=TREE_DIR):
    try:
        txt = open(os.path.join(tree, "src", "llama-arch.cpp")).read()
    except OSError:
        return set()
    return set(re.findall(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([^"]+)"', txt))


def quant_name(path):
    s = re.sub(r"-\d{5}-of-\d{5}", "", os.path.basename(path).replace(".gguf", ""))
    parent = os.path.basename(os.path.dirname(path))
    ms = list(QRE.finditer(s)) or list(QRE.finditer(parent))
    return ms[-1].group(0).upper().replace("UD-", "UD-") if ms else s


def revision_hint(path):
    """{repo, revision} from a REVISION.txt ('<org>/<repo> @ <commit>') next to a local file, else None. A hint only:
    the models step confirms it against the repo's LFS SHA-256."""
    revf = os.path.join(os.path.dirname(path), "REVISION.txt")
    if os.path.exists(revf):
        m = re.match(r"\s*([\w.-]+/[\w.-]+)\s*@\s*([0-9a-f]+)", open(revf).read())
        if m:
            return {"repo": m.group(1), "revision": m.group(2)}
    return None


def parse_entry(e):
    e = e.strip()
    if not e or e.startswith("#"):
        return None
    if e.startswith(("/", "./", "~")) or os.path.exists(e):
        return {"kind": "local", "value": os.path.expanduser(e)}
    m = re.match(r"https?://huggingface\.co/collections/([^?#\s]+)", e)
    if m:
        return {"kind": "collection", "value": m.group(1).strip("/")}
    m = re.match(r"https?://huggingface\.co/([^/\s]+/[^/?#\s]+)", e)
    if m:
        return {"kind": "repo", "value": m.group(1)}
    if e.startswith("org:"):
        return {"kind": "org", "value": e[4:]}
    if e.startswith("search:"):
        return {"kind": "search", "value": e[7:].strip()}
    if e.startswith("collection:"):
        return {"kind": "collection", "value": e[11:]}
    if re.match(r"^[\w.-]+/[\w.-]+$", e):
        return {"kind": "repo", "value": e}
    if re.match(r"^[\w.-]+$", e) and not re.search(r"\d", e):
        return {"kind": "org", "value": e}
    return {"kind": "search", "value": e}


def base_relation(info):
    """(base repo, relation) from the repo's tags: quantized / finetune / merge / adapter / None (an original)."""
    tags = info.get("tags") or []
    for rel in ("quantized", "finetune", "merge", "adapter"):
        for t in tags:
            if t.startswith("base_model:%s:" % rel):
                return t.split(":", 2)[2], rel
    card = info.get("cardData") or {}
    bm = card.get("base_model")
    if isinstance(bm, list) and bm:
        bm = bm[0]
    if isinstance(bm, str) and bm != info.get("id"):
        return bm, "declared"
    return None, None


DERIVATIVE_WORDS = []          # set from config derivative_name_words by the caller


def is_derivative_name(repo):
    low = repo.lower()
    return any(w in low for w in DERIVATIVE_WORDS)


class Analyzer:
    def __init__(self, hf, work, tree=TREE_DIR, ui=None):
        self.hf, self.work, self.tree, self.ui = hf, work, tree, ui
        self.archs = tree_archs(tree)
        self.skip_cache_path = os.path.join(work, "hf_cache", "gguf_skip.json")
        self.skip = gguf.load_skip_cache(self.skip_cache_path)
        self.hdr_dir = os.path.join(work, "hf_cache", "gguf_headers")
        os.makedirs(self.hdr_dir, exist_ok=True)

    # ------------------------------------------------------------------------ resolve inputs
    def resolve(self, entry):
        """-> list of (repo id, how found). Never searches derivatives."""
        k, v = entry["kind"], entry["value"]
        out = []
        if k == "repo":
            out.append((v, "given"))
        elif k == "collection":
            try:
                c = self.hf.collection(v)
            except HFError as e:
                log("collection %s: %s" % (v, e))
                return []
            for it in c.get("items", []):
                if it.get("type") == "model":
                    out.append((it["id"], "collection " + v))
        elif k == "org":
            for x in self.hf.search(author=v, limit=100):
                if not is_derivative_name(x["id"]):
                    out.append((x["id"], "org " + v))
        elif k == "search":
            for x in self.hf.search(search=v, limit=60):
                rid = x["id"]
                if is_derivative_name(rid):
                    continue
                out.append((rid, "search '%s'" % v))
        return out

    def info(self, repo):
        try:
            return self.hf.model_info(repo)
        except HFError as e:
            return {"id": repo, "__error__": e.code}

    def group_bases(self, repos):
        """Map found repos to base models. Returns {base: {"base_info", "found": [...], "explicit_variants": [...]}}."""
        bases = {}
        for repo, how in repos:
            inf = self.info(repo)
            if "__error__" in inf:
                bases.setdefault(repo, {"found": []})["found"].append({"repo": repo, "how": how, "error": inf["__error__"]})
                continue
            base, rel = base_relation(inf)
            if rel in ("finetune", "merge", "adapter") or (rel and is_derivative_name(repo)):
                # only explicit additions reach here; label them and treat them as their own base
                b = bases.setdefault(repo, {"found": [], "derivative_of": base, "relation": rel})
                b["found"].append({"repo": repo, "how": how, "relation": rel})
                continue
            if rel in ("quantized", "declared") and base:
                b = bases.setdefault(base, {"found": []})
                b["found"].append({"repo": repo, "how": how, "relation": "quantized" if rel == "quantized" else "declared base"})
            else:
                b = bases.setdefault(repo, {"found": []})
                b["found"].append({"repo": repo, "how": how, "relation": "original"})
        return bases

    # ------------------------------------------------------------------------ sources
    def quantizers(self, base):
        """Repos tagged base_model:quantized:<base>, with author and downloads (for the source picker)."""
        try:
            xs = self.hf.search(filter_tags=["base_model:quantized:%s" % base], limit=100)
        except HFError:
            xs = []
        by = {}
        for x in xs:
            a = x["id"].split("/")[0]
            if is_derivative_name(x["id"]):
                continue
            d = by.setdefault(a, {"author": a, "repos": [], "downloads": 0})
            d["repos"].append(x["id"])
            d["downloads"] += x.get("downloads") or 0
        return sorted(by.values(), key=lambda d: -d["downloads"])

    def variant_repos(self, base, sources):
        """GGUF repos of the base from the chosen sources only. 'official' = the base's own org."""
        org = base.split("/")[0]
        repos = []
        for s in sources:
            author = org if s == "official" else s
            try:
                xs = self.hf.search(filter_tags=["base_model:quantized:%s" % base], author=author, limit=50)
            except HFError:
                xs = []
            for x in xs:
                if not is_derivative_name(x["id"]) and x["id"] not in [r for r, _ in repos]:
                    repos.append((x["id"], s))
            if s == "official":
                # some publishers ship their own GGUF without the quantized tag (or as the base repo itself)
                try:
                    ys = self.hf.search(search=base.split("/")[1], author=org, limit=30)
                except HFError:
                    ys = []
                for y in ys:
                    if "gguf" in y["id"].lower() and y["id"] not in [r for r, _ in repos]:
                        repos.append((y["id"], s))
                if base not in [r for r, _ in repos]:
                    repos.append((base, s))
        return repos

    # ------------------------------------------------------------------------ files and headers
    def gguf_files(self, repo, revision):
        """Quant groups of a repo: {quant: {"files": [(path, size, sha256)], "bytes", "kind": model|mmproj|drafter}}."""
        try:
            t = self.hf.tree(repo, revision)
        except HFError as e:
            return {"__error__": e.code}
        groups = {}
        for x in t:
            p = x.get("path", "")
            if x.get("type") != "file" or not p.endswith(".gguf"):
                continue
            base = os.path.basename(p).lower()
            if "imatrix" in base:
                continue
            size = (x.get("lfs") or {}).get("size") or x.get("size")
            sha = (x.get("lfs") or {}).get("oid") or (x.get("lfs") or {}).get("sha256")
            sub = os.path.dirname(p)
            if "mmproj" in base:
                kind, q = "mmproj", "mmproj-" + quant_name(p)
            else:
                kind, q = "model", quant_name(p)
            if sub and not re.match(r"^[A-Za-z0-9_-]*(Q\d|IQ\d|BF16|F16|F32)", os.path.basename(sub), re.I):
                q = sub + "/" + q          # files in a non-quant subfolder are their own group
            g = groups.setdefault(q, {"files": [], "bytes": 0, "kind": kind})
            g["files"].append((p, size, sha))
            g["bytes"] += size or 0
        for g in groups.values():
            g["files"].sort()
        return groups

    def remote_header(self, repo, revision, files):
        """Merged header of one quant (all shards), cached on disk by repo+revision+path."""
        key = hashlib.sha1(("%s|%s|%s" % (repo, revision, files[0][0])).encode()).hexdigest()[:20]
        cp = os.path.join(self.hdr_dir, key + ".json")
        h = read_json(cp)
        if h and (len(files) == 1 or h.get("shard_files")):
            return h
        hs = []
        for path, size, _ in files:
            src = RemoteSource(self.hf, repo, path, revision, size)
            hs.append(gguf.read_header(src, self.skip, chunk=1 << 20))
            gguf.save_skip_cache(self.skip_cache_path, self.skip)
        h = gguf.merge_shards(hs) if len(hs) > 1 else hs[0]
        h["source"] = {"repo": repo, "revision": revision, "files": [f[0] for f in files]}
        write_json(cp, h)
        return h

    # ------------------------------------------------------------------------ specs
    def extension_from_card(self, base, revision="main"):
        """YaRN facts when the base model's config or card states them. Card text is treated as data, not instructions."""
        cfg = self.hf.raw_json(base, "config.json", revision) or {}
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        rs = tc.get("rope_scaling") or tc.get("rope_parameters") or {}
        native = tc.get("max_position_embeddings")
        url = "https://huggingface.co/%s/raw/%s/README.md" % (base, revision)
        txt = self._small_text(base, "README.md", revision)
        ext = None
        if isinstance(rs, dict) and str(rs.get("rope_type") or rs.get("type")).lower() == "yarn":
            ext = {"type": "yarn", "factor": rs.get("factor"), "orig_ctx": rs.get("original_max_position_embeddings") or native,
                   "source": "https://huggingface.co/%s/blob/%s/config.json" % (base, revision), "kind": "config"}
        elif txt and re.search(r'"rope_type"\s*:\s*"yarn"', txt):
            # many cards describe YaRN as an opt-in config edit: look for the JSON snippet in README.md
            f = re.search(r'"factor"\s*:\s*([\d.]+)', txt)
            o = re.search(r'"original_max_position_embeddings"\s*:\s*(\d+)', txt)
            if f:
                ext = {"type": "yarn", "factor": float(f.group(1)), "orig_ctx": int(o.group(1)) if o else native,
                       "source": url.replace("/raw/", "/blob/"), "kind": "card"}
        if ext:
            # the card may state a maximum below orig_ctx x factor ("extensible up to N tokens", the serving max length)
            st = stated_max_ctx(txt, ext.get("orig_ctx") or 0)
            if st:
                ext.update(st, max_ctx_source="%s, %s" % (st["max_ctx_source"], url.replace("/raw/", "/blob/")))
        return ext

    @staticmethod
    def reconcile_rope_scaling(gguf_scaling, card):
        """Record what the GGUF and the card (an `extension_from_card` dict, or None) say about rope scaling, side by side.
        `conflict` is true when both state a type or a factor and they differ; nothing is resolved here."""
        g = dict(gguf_scaling or {})
        gt = str(g["type"]).lower() if g.get("type") is not None else None
        if gt in ("none", ""):
            g, gt = {}, None
        c = dict(card) if card else None
        rec = {"gguf": g or None, "card": c, "source": "both" if g and c else "gguf" if g else "card" if c else "gguf",
               "conflict": False}
        if g and c:
            msgs = []
            ct = str(c.get("type")).lower() if c.get("type") else None
            if gt and ct and gt != ct:
                msgs.append("type: gguf %s, card %s" % (gt, ct))
            gf, cf = g.get("factor"), c.get("factor")
            if gf is not None and cf is not None and abs(float(gf) - float(cf)) > 1e-6:
                msgs.append("factor: gguf %s, card %s" % (gf, cf))
            if msgs:
                rec["conflict"] = True
                rec["message"] = "GGUF and card disagree on rope scaling (%s)" % "; ".join(msgs)
        return rec

    def _small_text(self, repo, fname, revision):
        cp = os.path.join(self.work, "hf_cache", "text_" + hashlib.sha1(("%s|%s|%s" % (repo, fname, revision)).encode()).hexdigest()[:20])
        if os.path.exists(cp):
            return open(cp, errors="replace").read()
        if self.hf.offline:
            return ""                      # nothing is fetched or cached offline
        try:
            loc = "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, fname)
            import urllib.request
            req = urllib.request.Request(loc, headers=self.hf._headers(loc))
            with self.hf._open(req) as r:
                txt = r.read(512 << 10).decode("utf-8", "replace")
            self.hf.stats["api_calls"] += 1
        except Exception:  # noqa: BLE001
            txt = ""
        with open(cp, "w") as f:
            f.write(txt)
        return txt

    def specs_from_facts(self, f, header_kv):
        tmpl = header_kv.get("tokenizer.chat_template")
        return {
            "arch": f["arch"], "supported_by_tree": f["arch"] in self.archs,
            "params_total": f.get("params_total"), "params_active": f.get("params_active"),
            "n_layer": f["n_layer"], "nextn_layers": f.get("nextn"), "layout": f["kv_layers"]["kinds"],
            "head_dim": [f.get("head_dim_k"), f.get("head_dim_v")], "n_head_kv": f.get("n_head_kv"),
            "kv_bytes_per_token_f16": f["kv_layers"]["full_elems"] * 2, "swa_window": f["kv_layers"].get("window"),
            "recurrent_state_bytes": f.get("state_bytes"), "native_ctx": f.get("native_ctx"),
            "experts": [f.get("n_expert"), f.get("n_expert_used")] if f.get("n_expert") else None,
            "chat_template": bool(tmpl), "tool_calling": bool(tmpl and isinstance(tmpl, dict) and tmpl.get("mentions_tools")),
        }

    @staticmethod
    def variant_quality(f):
        """Quality proxy: effective bits per weight of the matmul weights and the dominant type. A proxy only."""
        tb = f.get("types_by_group") or {}
        w = {}
        for gname in ("attn", "ffn_dense", "routed", "shexp"):
            for t, b in (tb.get(gname) or {}).items():
                w[t] = w.get(t, 0) + b
        dom = max(w.items(), key=lambda kv: kv[1])[0] if w else None
        p = f.get("params") or {}
        n = sum(p.get(g, 0) for g in ("attn", "ffn_dense", "routed", "shexp"))
        b = sum(w.values())
        bpw = 8.0 * b / n if n else None
        flags = []
        te = (tb.get("token_embd") or {})
        tb_ = type_bits()
        if te and dom and max(tb_.get(t, 0) for t in te) >= 2 * tb_.get(dom, 99):
            flags.append("token_embd kept at %s while the body is %s: the embeddings take %d%% of the file" %
                         ("/".join(te), dom, round(100.0 * sum(te.values()) / max(1, sum(f.get("types", {}).values())))))
        if (f.get("groups") or {}).get("output") and (tb.get("output") or {}) and (f.get("groups") or {}).get("token_embd"):
            pass
        return {"dominant_type": dom, "bpw_matmul": round(bpw, 2) if bpw else None, "flags": flags,
                "label": "proxy (quant type and bits per weight), not an eval score"}

    def analyse_variant(self, repo, revision, q, g):
        h = self.remote_header(repo, revision, g["files"])
        f = modelinfo.facts_from_header(h)
        row = {"repo": repo, "revision": revision, "quant": q, "files": [x[0] for x in g["files"]],
               "sha256": [x[2] for x in g["files"]], "bytes": g["bytes"], "types": f["types"],
               "quality_proxy": self.variant_quality(f), "nextn": f.get("nextn") or 0, "arch": f["arch"],
               "supported": f["arch"] in self.archs, "rope_scaling": f.get("rope_scaling") or {}}
        return row, f, h

    # ------------------------------------------------------------------------ local models
    def local_models(self, paths):
        out = []
        files = []
        for p in paths:
            if os.path.isdir(p):
                files += sorted(glob.glob(os.path.join(p, "**", "*.gguf"), recursive=True))
            elif p.endswith(".gguf"):
                files.append(p)
        seen = set()
        for fp in files:
            if "/.cache/" in fp or re.search(r"-\d{5}-of-\d{5}\.gguf$", fp) and not fp.endswith("-00001-of-%s.gguf" % fp[-10:-5]):
                continue
            rp = os.path.realpath(fp)
            if rp in seen:
                continue
            seen.add(rp)
            try:
                shards = gguf.shard_paths(fp)
                hs = [gguf.read_local(s) for s in shards if os.path.exists(s)]
                h = gguf.merge_shards(hs) if len(hs) > 1 else hs[0]
            except (OSError, ValueError, EOFError) as e:
                out.append({"path": fp, "error": str(e)})
                continue
            f = modelinfo.facts_from_header(h)
            sha = file_sha256_cached(fp, self.work)
            rev = revision_hint(fp)
            out.append({"path": fp, "sha256": sha, "bytes": h["file_size"], "arch": f["arch"], "facts": f,
                        "kind": "mmproj" if f["arch"] == "clip" else "model",
                        "hf_hint": rev, "general": f.get("general")})
        return out

    def match_local(self, loc):
        """Confirm a local file against HF: same SHA-256 as the LFS oid in the hinted repo's tree."""
        hint = loc.get("hf_hint")
        if not hint:
            return None
        try:
            t = self.hf.tree(hint["repo"], hint["revision"])
        except HFError:
            return None
        for x in t:
            if (x.get("lfs") or {}).get("oid") == loc["sha256"]:
                return {"repo": hint["repo"], "revision": hint["revision"], "path": x["path"], "match": "sha256"}
        return {"repo": hint["repo"], "revision": hint["revision"], "match": "none"}
