"""Model facts from a GGUF header: layer layout, KV bytes per token, recurrent state, tensor groups and types.

Only generic rules over GGUF keys and tensor names live here. Memory (weights per device, KV/state per context,
compute buffers) is taken from llama.cpp's own dry run (opt.memory), never from rules re-implemented here.
"""
import collections
import re

from .gguf import type_name


def arch_kv(kv):
    a = kv.get("general.architecture", "")
    return a, {k[len(a) + 1:]: v for k, v in kv.items() if k.startswith(a + ".")}


def per_layer(v, n, default=None):
    if isinstance(v, list):
        return [x for x in v[:n]] + [v[-1]] * max(0, n - len(v))
    return [v if v is not None else default] * n


def _mx(v):
    if isinstance(v, list):
        return max(v) if v else 0
    return v or 0


def kv_spec(arch, akv, n_main, n_layer):
    """Layer layout from generic header keys only (no per-architecture rules):
      <arch>.full_attention_interval      every k-th layer has attention, the others are recurrent/linear
      <arch>.attention.sliding_window_pattern (list or period) and .sliding_window: SWA layers
      <arch>.attention.head_count_kv as a per-layer list: 0 means the layer has no KV
    The authoritative memory numbers come from llama.cpp itself (opt.memory); this layout is for display and for
    the KV-per-token rows of the specs table. 'derived_from' says which keys were used."""
    n_embd = akv.get("embedding_length") or 0
    heads = per_layer(akv.get("attention.head_count"), n_layer)
    hkv = per_layer(akv.get("attention.head_count_kv"), n_layer)
    klen = akv.get("attention.key_length") or (n_embd // heads[0] if heads and heads[0] else 0)
    vlen = akv.get("attention.value_length") or klen
    klen_s = akv.get("attention.key_length_swa") or klen
    vlen_s = akv.get("attention.value_length_swa") or vlen
    win = akv.get("attention.sliding_window") or 0
    if isinstance(win, list):
        win = max(w for w in win if w) if any(win) else 0
    pat = akv.get("attention.sliding_window_pattern")
    fai = akv.get("full_attention_interval")
    used = []
    kinds = collections.Counter()
    full = swa = 0
    has_rec = any(k.startswith(("ssm.", "kda.", "shortconv", "rwkv", "wkv", "linear_attn")) for k in akv)
    for il in range(n_main):
        if fai:
            attn = (il + 1) % fai == 0
            used.append("full_attention_interval") if il == 0 else None
        else:
            attn = (hkv[il] or 0) > 0
        if not attn:
            kinds["recurrent" if (has_rec or fai) else "none"] += 1
            continue
        is_swa = False
        if win:
            if isinstance(pat, list):
                is_swa = bool(pat[il]) if il < len(pat) else False
            elif isinstance(pat, int) and pat > 0:
                is_swa = (il % pat) < pat - 1
        if is_swa:
            kinds["swa"] += 1
            swa += (hkv[il] or 0) * (klen_s + vlen_s)
        else:
            kinds["full"] += 1
            full += (hkv[il] or 0) * (klen + vlen)
    derived = [k for k, present in (("full_attention_interval", bool(fai)), ("sliding_window_pattern", pat is not None),
                                    ("head_count_kv per layer", isinstance(akv.get("attention.head_count_kv"), list)))
               if present] or ["head_count_kv (uniform)"]
    return dict(kinds=dict(kinds), full_elems=full, swa_elems=swa, window=win, full_layers=kinds.get("full", 0),
                derived_from=derived, mla="attention.key_length_mla" in akv)


def state_bytes(arch, akv, spec):
    """Recurrent state per sequence from generic ssm.* keys (f32); None when the layout is not covered by these keys.
    llama.cpp's own projection (opt.memory) is authoritative."""
    n_rec = spec["kinds"].get("recurrent", 0)
    if not n_rec:
        return 0
    if "ssm.inner_size" in akv:
        inner, st = akv["ssm.inner_size"], akv.get("ssm.state_size", 0)
        g, k = akv.get("ssm.group_count", 1), akv.get("ssm.conv_kernel", 1)
        return n_rec * ((k - 1) * (inner + 2 * g * st) + st * inner) * 4
    return None


def classify(name, layer, n_main):
    if name.startswith("token_embd"):
        return "token_embd"
    if name.startswith(("per_layer_token_embd", "ple_", "engram")):
        return "per_layer_embd"
    if name.startswith("output."):
        return "output"
    if layer is not None and layer >= n_main:
        return "mtp_routed" if "_exps" in name else "mtp"
    if "_exps" in name or ".exps" in name:
        return "routed"
    if "_shexp" in name or "shared_expert" in name:
        return "shexp"
    if layer is None:
        return "other"
    part = name.split(".")[2] if name.count(".") >= 2 else name
    if part.startswith(("ffn_gate_inp", "exp_probs", "ffn_router", "ffn_gate_bias", "ffn_latent")):
        return "router"
    if part.startswith("ffn_"):
        return "ffn_dense"
    if part.startswith(("attn", "indexer", "ssm", "time_mix", "shortconv", "conv", "linear_attn", "kda", "wkv", "csa",
                        "hca", "compress", "dsa", "mla")):
        return "attn"
    if "norm" in part:
        return "norm"
    return "layer_other"


def summarize_tensors(tensors, n_main):
    grp, par, types = collections.Counter(), collections.Counter(), collections.Counter()
    type_by_group = collections.defaultdict(collections.Counter)
    moe_layers, layer_bytes = set(), collections.Counter()
    max_routed_t = max_layer_t = 0
    for t in tensors:
        name, dims, ty, off, sz = t[:5]
        m = re.match(r"blk\.(\d+)\.", name)
        layer = int(m.group(1)) if m else None
        c = classify(name, layer, n_main)
        n = 1
        for d in dims:
            n *= d
        grp[c] += sz
        par[c] += n
        types[type_name(ty)] += sz
        type_by_group[c][type_name(ty)] += sz
        if c == "routed":
            moe_layers.add(layer)
            max_routed_t = max(max_routed_t, sz)
        elif layer is not None and c != "mtp":
            max_layer_t = max(max_layer_t, sz)
        if layer is not None and c not in ("mtp", "mtp_routed"):
            layer_bytes[layer] += sz
    return dict(groups=dict(grp), params=dict(par), types=dict(types),
                types_by_group={k: dict(v) for k, v in type_by_group.items()},
                moe_layers=len(moe_layers), max_routed_tensor=max_routed_t, max_layer_tensor=max_layer_t,
                layer_bytes=[layer_bytes[i] for i in range(n_main)])


def is_moe(facts, tensors=None):
    """True for a mixture-of-experts model, from the GGUF only: an expert count above 1, routed parameters in the tensor
    summary, or (when the tensor list is given) tensors named like `blk.N.ffn_{up,gate,down,gate_up}_exps.weight`."""
    if (facts.get("n_expert") or 0) > 1 or ((facts.get("params") or {}).get("routed") or 0) > 0:
        return True
    return any(re.search(r"\.ffn_(up|gate|down|gate_up)_exps\.", t[0] if isinstance(t, (list, tuple)) else str(t)) for t in tensors or [])


ROPE_SCALING_KEYS = ("type", "factor", "original_context_length", "yarn_ext_factor", "yarn_attn_factor",
                     "yarn_beta_fast", "yarn_beta_slow", "yarn_log_multiplier", "alpha", "attn_factor", "finetuned")


def rope_scaling_from_rope(rope):
    """The `rope.scaling.*` keys of a GGUF as one dict; keys the file does not carry stay absent (empty dict: none)."""
    out = {}
    for k in ROPE_SCALING_KEYS:
        v = rope.get("rope.scaling." + k)
        if v is not None:
            out[k] = v
    return out


def facts_from_header(h):
    """The model and quant facts the estimator needs, from one (merged) GGUF header."""
    kv = h["kv"]
    a, akv = arch_kv(kv)
    n_layer = akv.get("block_count") or 0
    nextn = akv.get("nextn_predict_layers") or 0
    n_main = n_layer - nextn if nextn else n_layer
    heads = akv.get("attention.head_count")
    heads0 = heads[0] if isinstance(heads, list) else heads
    spec = kv_spec(a, akv, n_main, n_layer) if n_layer else dict(kinds={}, full_elems=0, swa_elems=0, window=0, mla=False,
                                                                 full_layers=0, derived_from=[])
    hq = per_layer(heads, n_layer or 1)
    n_embd = akv.get("embedding_length") or 0
    klen = akv.get("attention.key_length") or (n_embd // hq[0] if hq and hq[0] else 0)
    vlen = akv.get("attention.value_length") or klen
    sm = summarize_tensors(h["tensors"], n_main)
    vocab = akv.get("vocab_size")
    if not vocab:
        for t in h["tensors"]:
            if t[0] in ("token_embd.weight", "output.weight") and len(t[1]) == 2:
                vocab = t[1][1]
                break
    # attention FLOPs per token per attended position (QK^T + PV) over the full-attention layers
    n_full = spec["kinds"].get("full", 0)
    att_full = 2 * (hq[0] or 0) * (klen + vlen) * n_full
    n_swa = spec["kinds"].get("swa", 0)
    ks = akv.get("attention.key_length_swa") or klen
    vs = akv.get("attention.value_length_swa") or vlen
    att_swa = 2 * (hq[0] or 0) * (ks + vs) * n_swa
    rope = {k: v for k, v in akv.items() if k.startswith("rope.") and not isinstance(v, dict)}
    out = dict(
        arch=a, n_layer=n_layer, nextn=nextn, n_main=n_main, n_embd=n_embd, n_head=heads0,
        n_head_kv=_mx(akv.get("attention.head_count_kv")), head_dim_k=klen, head_dim_v=vlen,
        n_vocab=vocab, n_expert=akv.get("expert_count"), n_expert_used=_mx(akv.get("expert_used_count")) or None,
        ff_dense=_mx(akv.get("feed_forward_length")), ff_exp=_mx(akv.get("expert_feed_forward_length")),
        native_ctx=akv.get("context_length"), rope=rope, rope_scaling=rope_scaling_from_rope(rope),
        kv_layers=spec, state_bytes=state_bytes(a, akv, spec), att_coef_full=att_full, att_coef_swa=att_swa,
        file_bytes=h.get("file_size"), n_tensors=len(h["tensors"]),
        general={k: kv[k] for k in ("general.name", "general.size_label", "general.file_type", "general.license",
                                    "general.base_model.0.repo_url", "general.base_model.0.name") if k in kv},
        dflash={k[len(a) + 1:]: v for k, v in kv.items() if a == "dflash" and k.startswith(a + ".")} if a == "dflash" else None,
    )
    out.update(sm)
    # parameters: dense = everything but routed experts; active = dense + routed * k / E
    p = sm["params"]
    E, k = out["n_expert"] or 0, out["n_expert_used"] or 0
    tot = sum(v for kk, v in p.items() if kk not in ("mtp", "mtp_routed"))
    nonexp = sum(v for kk, v in p.items() if kk not in ("token_embd", "per_layer_embd", "routed", "mtp", "mtp_routed", "output"))
    outp = p.get("output", 0) or p.get("token_embd", 0)
    out["params_total"] = tot
    out["params_active"] = nonexp + (p.get("routed", 0) * k / E if E else 0) + outp
    out["params_active_no_output"] = nonexp + (p.get("routed", 0) * k / E if E else 0)
    return out


def kv_bytes_per_token(f, kv_type_bits):
    """KV bytes per token per sequence for the full-attention layers (SWA layers are capped at the window)."""
    return f["kv_layers"]["full_elems"] * kv_type_bits / 8.0
