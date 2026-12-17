# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/common.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: roles come from the corpus by construction, plus the file formats, numerics and config. The changes are under the llama.cpp licence (MIT, the ggml authors).
"""Shared helpers of the quality suite: formats, safetensors IO, splitmix64, the cut, the leftover, the tail samples,
roles, the smoke slice, the config defaults and the scrubbed environment.

Credit: method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo)."""
import hashlib
import json
import math
import os
import re
import struct

import numpy as np

CREDIT = "Method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo)"
HERE = os.path.dirname(os.path.abspath(__file__))
TREE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # tools/ext/quality_suite -> the source tree
M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
ROLE_BOS, ROLE_ASSISTANT, ROLE_OTHER = 0, 1, 2

# method parameters, not model or machine facts; every run records them
DEFAULTS = {
    "qsuite_tau": 1e-6, "qsuite_cap": 256, "qsuite_tail_samples": 8, "qsuite_seed": 0,
    "qsuite_max_new": {"chat": 512, "code": 768, "reasoning": 768, "multilingual": 512, "tool": 512},
    "qsuite_max_len": 4096, "qsuite_min_new": 64, "qsuite_n_ctx": None,
    "qsuite_smoke_stride": 10, "qsuite_boot": 2000, "qsuite_gate_k_se": 2, "qsuite_budget_k": None,
    "qsuite_bias_frac": 0.1, "qsuite_bias_rows": 2048, "qsuite_noise_threads": [],
    # reused from the optimizer config (same defaults as opt/config.py)
    "kld_ref_args": ["-ctk", "f16", "-ctv", "f16"], "kld_noise_variants": [256], "disk_floor_gib": 10,
    "measurements_store": None,
}


def load_config(path=None):
    """DEFAULTS with the optimizer config file (JSON) laid over them."""
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def context_size(cfg):
    """The one n_ctx of the reference and every session run: max_len rounded up to 256, or a larger configured value."""
    base = -(-int(cfg["qsuite_max_len"]) // 256) * 256
    v = cfg.get("qsuite_n_ctx")
    if v is None:
        return base
    if int(v) < base:
        raise ValueError("qsuite_n_ctx %s is smaller than max_len rounded to 256 (%d)" % (v, base))
    return int(v)


# ---------------------------------------------------------------------------------------------------- optimizer
def optimizer_path():
    return os.path.join(os.path.dirname(os.path.dirname(HERE)), "optimizer")


def ensure_optimizer_path():
    p = os.path.normpath(optimizer_path())
    import sys
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def env_scrub_prefixes():
    ensure_optimizer_path()
    from opt import kld
    return kld.ENV_SCRUB


def scrubbed_env(extra=None, base=None):
    """The caller's environment without the names of opt.kld.ENV_SCRUB, plus only what the suite sets."""
    pre = tuple(env_scrub_prefixes())
    env = {k: v for k, v in (os.environ if base is None else base).items() if not k.startswith(pre)}
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


# ---------------------------------------------------------------------------------------------------- safetensors
ST_DTYPES = {"I32": np.dtype("<i4"), "U8": np.dtype("u1"), "I64": np.dtype("<i8"), "F32": np.dtype("<f4"),
             "F64": np.dtype("<f8")}
ST_NAMES = {np.dtype(v).str: k for k, v in ST_DTYPES.items()}
ST_MAX_HEADER = 100 * 1000 * 1000


def st_save(path, tensors, metadata):
    """Deterministic bytes: tensors sorted by name, header padded with spaces to a multiple of 8."""
    hdr = {"__metadata__": {k: str(metadata[k]) for k in sorted(metadata)}}
    chunks, off = [], 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        dt = ST_NAMES.get(a.dtype.newbyteorder("<").str)
        if dt is None:
            raise ValueError("tensor %s: dtype %s is not supported" % (name, a.dtype))
        raw = a.astype(ST_DTYPES[dt], copy=False).tobytes()
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    h = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for c in chunks:
            f.write(c)


def st_load(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("%s: truncated (no header length)" % path)
        n = struct.unpack("<Q", raw)[0]
        if n > ST_MAX_HEADER:
            raise ValueError("%s: header of %d bytes is too large" % (path, n))
        hb = f.read(n)
        if len(hb) != n:
            raise ValueError("%s: truncated header" % path)
        try:
            hdr = json.loads(hb.decode("utf-8"))
        except ValueError as e:
            raise ValueError("%s: bad header: %s" % (path, e))
        data = f.read()
    meta = hdr.pop("__metadata__", {}) or {}
    spans, tensors = [], {}
    for name, t in hdr.items():
        dt = ST_DTYPES.get(t.get("dtype"))
        if dt is None:
            raise ValueError("%s: tensor %s has unknown dtype %r" % (path, name, t.get("dtype")))
        a, b = t["data_offsets"]
        if not (0 <= a <= b <= len(data)):
            raise ValueError("%s: tensor %s offsets %d..%d are outside the data (%d bytes)" % (path, name, a, b, len(data)))
        shape = tuple(int(x) for x in t["shape"])
        if int(np.prod(shape, dtype=np.int64)) * dt.itemsize != b - a:
            raise ValueError("%s: tensor %s size does not match its shape" % (path, name))
        spans.append((a, b, name))
        tensors[name] = np.frombuffer(data, dtype=dt, count=int(np.prod(shape, dtype=np.int64)), offset=a).reshape(shape).copy()
    spans.sort()
    for (a1, b1, n1), (a2, b2, n2) in zip(spans, spans[1:]):
        if a2 < b1:
            raise ValueError("%s: tensors %s and %s overlap" % (path, n1, n2))
    return tensors, meta


# ---------------------------------------------------------------------------------------------------- numerics
def splitmix64(state):
    """(new_state, output) of one splitmix64 step."""
    state = (state + GAMMA) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def uniforms(seed, conv, pos, m):
    """m uniforms in [0, 1) for the tail samples of row `pos` of conversation `conv`."""
    s = (int(seed) ^ (int(conv) << 32) ^ int(pos)) & M64
    out = []
    for _ in range(m):
        s, z = splitmix64(s)
        out.append((z >> 11) * 2.0 ** -53)
    return out


def splitmix_stream(seed, n):
    """n outputs of the splitmix64 stream of `seed`, as a uint64 array (the same values as repeated splitmix64)."""
    s = np.uint64(int(seed) & M64) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(GAMMA)
    z = s.copy()
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def log_softmax(logits):
    """(lp float64, argmax): m + log(sum exp(x - m)) summed sequentially in ascending id order; ties go to the smaller id."""
    x = np.asarray(logits, dtype=np.float32).astype(np.float64)
    m = float(x.max())
    e = np.exp(x - m)
    lse = m + math.log(float(np.cumsum(e)[-1]))
    return x - lse, int(np.argmax(x))


def head_cut(lp, tau, cap):
    """The shortest prefix (descending lp, ties to the smaller id) with cumulative probability >= 1 - tau, at most cap, at least 1."""
    lp = np.asarray(lp, dtype=np.float64)
    order = np.lexsort((np.arange(len(lp)), -lp))
    c = np.cumsum(np.exp(lp[order]))
    k = int(np.searchsorted(c, 1.0 - tau, side="left")) + 1
    k = max(1, min(k, cap, len(lp)))
    return order[:k].astype(np.int32)


def tail_mass(lp, head):
    """Sum of p over V without the head, sequential in ascending id order (never 1 - sum(head))."""
    lp = np.asarray(lp, dtype=np.float64)
    mask = np.ones(len(lp), dtype=bool)
    mask[np.asarray(head, dtype=np.int64)] = False
    p = np.exp(lp[mask])
    return float(np.cumsum(p)[-1]) if len(p) else 0.0


def tail_sample(lp, head, Lp, m, seed, conv, pos):
    """m ids i.i.d. from the reference tail, in ascending order (File format, Tail samples)."""
    lp = np.asarray(lp, dtype=np.float64)
    if m <= 0 or not Lp > 0:
        return np.zeros(0, dtype=np.int32)
    mask = np.ones(len(lp), dtype=bool)
    mask[np.asarray(head, dtype=np.int64)] = False
    ids = np.nonzero(mask)[0]
    p = np.exp(lp[ids])
    c = np.cumsum(p)
    u = np.sort(np.array(uniforms(seed, conv, pos, m)))
    idx = np.searchsorted(c, u * Lp, side="right")          # first index with c > u * Lp
    nz = np.nonzero(p > 0)[0]
    last = int(nz[-1]) if len(nz) else len(ids) - 1
    idx = np.where(idx >= len(ids), last, idx)
    return ids[idx].astype(np.int32)


def tail_boundary_hits(lp, head, Lp, m, seed, conv, pos, rel=1e-9):
    """How many of the m draws lie within rel * Lp of a cumulative boundary (they may differ between platforms)."""
    lp = np.asarray(lp, dtype=np.float64)
    mask = np.ones(len(lp), dtype=bool)
    mask[np.asarray(head, dtype=np.int64)] = False
    c = np.cumsum(np.exp(lp[mask]))
    u = np.array(uniforms(seed, conv, pos, m)) * Lp
    j = np.searchsorted(c, u, side="right")
    near = 0
    for v, i in zip(u, j):
        for b in (c[i - 1] if i > 0 else None, c[i] if i < len(c) else None):
            if b is not None and abs(v - b) <= rel * Lp:
                near += 1
                break
    return near


# ---------------------------------------------------------------------------------------------------- roles and rows
def roles_from_corpus(rec):
    """0 BOS at position 0 (when rec['bos']), 2 every other prompt token, 1 every generated token (the EOG included)."""
    n, npr = len(rec["ids"]), int(rec["n_prompt"])
    r = np.full(n, ROLE_OTHER, dtype=np.uint8)
    r[npr:] = ROLE_ASSISTANT
    if rec.get("bos", 1) and n:
        r[0] = ROLE_BOS
    return r


def rows_for_mode(rec, mode, roles=(1, 2)):
    """Positions i whose row (the distribution over token i + 1) exists in the reference."""
    r = roles_from_corpus(rec)
    n = len(r)
    if mode == "serve":
        return [i for i in range(max(0, n - 1)) if r[i + 1] == ROLE_ASSISTANT]
    keep = set(int(x) for x in roles)
    return [i for i in range(max(0, n - 1)) if int(r[i + 1]) in keep]


def smoke_convs(n_convs, stride=10):
    return [c for c in range(n_convs) if c % stride == 0]


# ---------------------------------------------------------------------------------------------------- binary files
class FormatError(ValueError):
    pass


def _u32(*vals):
    return struct.pack("<%dI" % len(vals), *vals)


def write_request(path, seqs, n_vocab, vocab_sha, serve):
    """seqs: dicts {tokens, n_prompt, conv_index, rows: [(pos, head_ids, tail_ids)]}."""
    if len(vocab_sha) != 64:
        raise FormatError("vocab_sha256 must be 64 hex characters")
    b = bytearray(b"QSRQ" + _u32(1, n_vocab, 1 if serve else 0) + vocab_sha.encode("ascii") + _u32(len(seqs)))
    for s in seqs:
        toks = np.asarray(s["tokens"], dtype="<i4")
        b += struct.pack("<3i", len(toks), int(s["n_prompt"]), int(s["conv_index"])) + toks.tobytes()
        b += struct.pack("<i", len(s["rows"]))
        for pos, head, tail in s["rows"]:
            if not 0 <= pos < len(toks) - 1:
                raise FormatError("row position %d is not below n_tok - 1" % pos)
            b += struct.pack("<3i", int(pos), len(head), len(tail))
            b += np.concatenate([np.asarray(head, "<i4"), np.asarray(tail, "<i4")]).astype("<i4").tobytes()
    with open(path, "wb") as f:
        f.write(bytes(b))


def read_request(path):
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 4 + 12 + 64 + 4 or buf[:4] != b"QSRQ":
        raise FormatError("%s: not a QSRQ request" % path)
    ver, n_vocab, flags = struct.unpack_from("<3I", buf, 4)
    if ver != 1:
        raise FormatError("%s: request version %d" % (path, ver))
    sha = buf[16:80].decode("ascii")
    n_seq = struct.unpack_from("<I", buf, 80)[0]
    off, seqs = 84, []
    try:
        for _ in range(n_seq):
            n_tok, n_prompt, conv = struct.unpack_from("<3i", buf, off)
            off += 12
            if n_tok < 0 or n_tok * 4 > len(buf) - off or not 0 <= n_prompt <= n_tok:
                raise FormatError("%s: bad sequence (n_tok %d, n_prompt %d)" % (path, n_tok, n_prompt))
            toks = np.frombuffer(buf, "<i4", n_tok, off).copy()
            off += 4 * n_tok
            n_rows = struct.unpack_from("<i", buf, off)[0]
            off += 4
            rows = []
            for _ in range(n_rows):
                pos, k, m = struct.unpack_from("<3i", buf, off)
                off += 12
                if pos < 0 or pos >= n_tok - 1 or k < 0 or m < 0:
                    raise FormatError("%s: bad row (pos %d, k %d, m %d)" % (path, pos, k, m))
                ids = np.frombuffer(buf, "<i4", k + m, off).copy()
                off += 4 * (k + m)
                rows.append((pos, ids[:k], ids[k:]))
            seqs.append({"tokens": toks, "n_prompt": n_prompt, "conv_index": conv, "rows": rows})
    except struct.error:
        raise FormatError("%s: truncated request" % path)
    if off != len(buf):
        raise FormatError("%s: %d trailing bytes" % (path, len(buf) - off))
    return {"version": ver, "n_vocab": n_vocab, "serve": bool(flags & 1), "vocab_sha256": sha, "seqs": seqs}


def request_shape(req):
    """(ks, ms) of every row in request order."""
    ks, ms = [], []
    for s in req["seqs"]:
        for _, h, t in s["rows"]:
            ks.append(len(h))
            ms.append(len(t))
    return ks, ms


def _header(buf, magic, path):
    if len(buf) < 24 or buf[:4] != magic:
        raise FormatError("%s: not a %s file" % (path, magic.decode()))
    ver, n_vocab, _res, n_rows = struct.unpack_from("<IIIQ", buf, 4)
    if ver != 1:
        raise FormatError("%s: version %d" % (path, ver))
    return n_vocab, n_rows


def write_qspj(path, n_vocab, rows):
    """rows: (leftover, target_lp, top1, lp array) in request order (used by the tests' fake projector)."""
    b = bytearray(b"QSPJ" + struct.pack("<IIIQ", 1, n_vocab, 0, len(rows)))
    for left, tl, top1, lp in rows:
        b += struct.pack("<ffi", left, tl, top1) + np.asarray(lp, "<f4").tobytes()
    with open(path, "wb") as f:
        f.write(bytes(b))


def read_qspj(path, ks, ms):
    with open(path, "rb") as f:
        buf = f.read()
    n_vocab, n_rows = _header(buf, b"QSPJ", path)
    if n_rows != len(ks) or len(ks) != len(ms):
        raise FormatError("%s: %d rows, the request has %d" % (path, n_rows, len(ks)))
    sizes = (np.asarray(ks, np.int64) + np.asarray(ms, np.int64) + 3) * 4
    if 24 + int(sizes.sum()) != len(buf):
        raise FormatError("%s: size %d does not match the request (expected %d)" % (path, len(buf), 24 + int(sizes.sum())))
    left = np.zeros(n_rows, np.float32)
    tgt = np.zeros(n_rows, np.float32)
    top1 = np.zeros(n_rows, np.int32)
    parts, off = [], 24
    for i, sz in enumerate(sizes):
        left[i], tgt[i], top1[i] = struct.unpack_from("<ffi", buf, off)
        parts.append(np.frombuffer(buf, "<f4", int(sz) // 4 - 3, off + 12))
        off += int(sz)
    return {"n_vocab": n_vocab, "leftover": left, "target_lp": tgt, "top1": top1,
            "lp": [p.copy() for p in parts]}


def write_qsrf(path, n_vocab, rows):
    """rows: dicts as read_qsrf returns them."""
    b = bytearray(b"QSRF" + struct.pack("<IIIQ", 1, n_vocab, 0, len(rows)))
    for r in rows:
        k, m = len(r["head_ids"]), len(r["tail_ids"])
        b += struct.pack("<4i2fi", r["seq_index"], r["pos"], k, m, r["leftover"], r["target_lp"], r["top1"])
        for key, dt in (("head_ids", "<i4"), ("head_lp", "<f4"), ("tail_ids", "<i4"), ("tail_lp", "<f4")):
            b += np.asarray(r[key], dt).tobytes()
    with open(path, "wb") as f:
        f.write(bytes(b))


def read_qsrf(path):
    with open(path, "rb") as f:
        buf = f.read()
    n_vocab, n_rows = _header(buf, b"QSRF", path)
    off, rows = 24, []
    try:
        for _ in range(n_rows):
            seq, pos, k, m, left, tl, top1 = struct.unpack_from("<4i2fi", buf, off)
            off += 28
            if k < 0 or m < 0:
                raise FormatError("%s: negative k or m" % path)
            hi = np.frombuffer(buf, "<i4", k, off).copy()
            off += 4 * k
            hl = np.frombuffer(buf, "<f4", k, off).copy()
            off += 4 * k
            ti = np.frombuffer(buf, "<i4", m, off).copy()
            off += 4 * m
            tlp = np.frombuffer(buf, "<f4", m, off).copy()
            off += 4 * m
            rows.append({"seq_index": seq, "pos": pos, "leftover": left, "target_lp": tl, "top1": top1,
                         "head_ids": hi, "head_lp": hl, "tail_ids": ti, "tail_lp": tlp})
    except (struct.error, ValueError):
        raise FormatError("%s: truncated reference rows" % path)
    if off != len(buf):
        raise FormatError("%s: %d trailing bytes" % (path, len(buf) - off))
    return n_vocab, rows


def write_qsdp(path, n_vocab, rows):
    b = bytearray(b"QSDP" + struct.pack("<IIIQ", 1, n_vocab, 0, len(rows)))
    for seq, pos, logits in rows:
        b += struct.pack("<2i", seq, pos) + np.asarray(logits, "<f4").tobytes()
    with open(path, "wb") as f:
        f.write(bytes(b))


def iter_qsdp(path):
    """Yields (seq_index, pos, logits float32[n_vocab]) one row at a time."""
    with open(path, "rb") as f:
        n_vocab, n_rows = _header(f.read(24), b"QSDP", path)
        for _ in range(n_rows):
            h = f.read(8)
            body = f.read(4 * n_vocab)
            if len(h) != 8 or len(body) != 4 * n_vocab:
                raise FormatError("%s: truncated dump" % path)
            seq, pos = struct.unpack("<2i", h)
            yield seq, pos, np.frombuffer(body, "<f4").copy()


SIDECAR_REQUIRED = ("format", "mode", "ok", "argv")
SIDECAR_OK_REQUIRED = ("env", "model_sha256", "model_sha256_all", "model_files", "model_sha256_source", "n_vocab", "vocab_sha256", "build_commit", "projector_sha256",
                       "binary_files", "n_ctx", "n_batch", "n_ubatch", "n_threads", "type_k", "type_v", "flash_attn",
                       "n_gpu_layers", "fit_params", "output_sha256")


def read_sidecar(path):
    with open(path) as f:
        d = json.load(f)
    need = SIDECAR_REQUIRED + (SIDECAR_OK_REQUIRED if d.get("ok") else ())
    miss = [k for k in need if k not in d]
    if miss:
        raise FormatError("%s: sidecar lacks %s" % (path, ", ".join(miss)))
    if d.get("format") != "llama-qsuite-sidecar-v1":
        raise FormatError("%s: sidecar format %r" % (path, d.get("format")))
    return d


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- arguments
ARG_ALIASES = {
    "-c": "-c", "--ctx-size": "-c", "-t": "-t", "--threads": "-t", "-b": "-b", "--batch-size": "-b",
    "-ub": "-ub", "--ubatch-size": "-ub", "-ctk": "-ctk", "--cache-type-k": "-ctk", "-ctv": "-ctv",
    "--cache-type-v": "-ctv", "-fa": "-fa", "--flash-attn": "-fa", "-ngl": "-ngl", "--gpu-layers": "-ngl",
    "--n-gpu-layers": "-ngl", "-dev": "-dev", "--device": "-dev", "-sm": "-sm", "--split-mode": "-sm",
    "-ts": "-ts", "--tensor-split": "-ts", "-mg": "-mg", "--main-gpu": "-mg", "--fit": "--fit", "-fit": "--fit",
    "-ot": "-ot", "--override-tensor": "-ot", "-m": "-m", "--model": "-m", "-ncmoe": "-ncmoe",
    "--n-cpu-moe": "-ncmoe",
}


def option_name(tok):
    """An option-name token as the parser sees it: the part before '=', with '_' turned into '-' in '--' names; '' for a non-option."""
    if len(tok) < 2 or not tok.startswith("-"):
        return ""
    n = tok.split("=", 1)[0]
    return n.replace("_", "-") if n.startswith("--") else n


# the same names as is_network_option() / the lora, control-vector and config-file refusals in llama-qsuite.cpp
NETWORK_OPTIONS = frozenset(("-hf", "-hfr", "--hf-repo", "-hff", "--hf-file", "-hft", "--hf-token", "-mu", "--model-url", "-dr",
                             "--docker-repo", "-mmu", "--mmproj-url", "--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"))
EXTRA_FILE_OPTIONS = frozenset(("--lora", "--lora-scaled", "--control-vector", "--control-vector-scaled", "--preset", "--config", "--config-file"))


def parse_args(args):
    """A flag list (or a string) -> list of (canonical flag, value or None) in order. `--flag=value` is split."""
    import shlex
    toks = shlex.split(args) if isinstance(args, str) else list(args)
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        val = None
        if t.startswith("--") and "=" in t:
            t, val = t.split("=", 1)
        flag = ARG_ALIASES.get(t, t)
        if val is None and i + 1 < len(toks) and (not toks[i + 1].startswith("-") or re.fullmatch(r"-\d+", toks[i + 1])):
            val = toks[i + 1]
            i += 1
        out.append((flag, val))
        i += 1
    return out


def arg_value(args, flag, default=None):
    v = default
    for f, x in parse_args(args):
        if f == flag:
            v = x
    return v


def normalize_args(args):
    """Canonical, sorted flag/value token list (the ref_key input)."""
    toks = []
    for f, v in sorted(parse_args(args), key=lambda x: (x[0], x[1] or "")):
        toks.append(f)
        if v is not None:
            toks.append(v)
    return toks


def set_arg(args, flag, value):
    """The token list with the (canonical) flag set to value, replacing earlier occurrences."""
    out = []
    for f, v in parse_args(args):
        if f != flag:
            out.append(f)
            if v is not None:
                out.append(v)
    return out + [flag, str(value)]


def run_logged(cmd, env, log_path):
    """Run a projector as an argument list (no shell), its output into a log file; the return code."""
    import subprocess
    with open(log_path, "w") as lf:
        return subprocess.run([str(c) for c in cmd], env=env, stdout=lf, stderr=subprocess.STDOUT).returncode


def jload(path):
    with open(path) as f:
        return json.load(f)


def jdump(path, obj, indent=None):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def write_bytes(path, data):
    with open(path, "wb") as f:
        f.write(data)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "AUTH")
RECORD_ENV_PREFIXES = ("LLAMA_EXT_", "GGML_", "LLAMA_ARG_", "CUDA_", "HIP_", "ROCR_", "ZE_", "ONEAPI_", "SYCL_")


def secret_name(name):
    return any(w in name.upper() for w in SECRET_WORDS)


def record_env(env):
    """The part of an environment that goes into store records and keys: the suite's own switches and device pins, never
    anything that looks like a secret."""
    return {k: v for k, v in sorted(env.items()) if k.startswith(RECORD_ENV_PREFIXES) and not secret_name(k)}


def qsdp_header(path):
    """(n_vocab, n_rows) of a dump file."""
    with open(path, "rb") as f:
        return _header(f.read(24), b"QSDP", path)


def model_files_of(model):
    """Basenames and sizes of the model file, or of all its shards (-0000N-of-0000M.gguf) in the same folder."""
    d, base = os.path.split(os.path.abspath(model))
    m = re.match(r"^(.*)-\d+-of-(\d+)\.gguf$", base)
    names = [base]
    if m:
        names = sorted(f for f in os.listdir(d) if re.match(r"^%s-\d+-of-%s\.gguf$" % (re.escape(m.group(1)), m.group(2)), f))
    return [{"file": n, "bytes": os.path.getsize(os.path.join(d, n))} for n in names]
