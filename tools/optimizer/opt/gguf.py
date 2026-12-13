"""GGUF header reader for local files and for remote files through HTTP range requests (no weights downloaded).

Reads the metadata (scalars and short arrays; long arrays are recorded as {type, n}) and the tensor table (name,
dims, type, offset, byte size). Remote reads skip the big tokenizer string arrays without downloading them when the
same array was seen before (same key, count and first bytes): the byte length is remembered in a small skip cache and
the position after the jump is validated, falling back to a sequential read if the check fails.

The type table is read at run time from the tree's gguf-py constants (no copied table, no third-party imports).
"""
import hashlib
import json
import os
import struct


def _load_types():
    """ggml type id -> (name, elements per block, bytes per block), read at run time from the tree's gguf-py
    (gguf-py/gguf/constants.py: GGMLQuantizationType and GGML_QUANT_SIZES), so new types are picked up without
    editing this file. The expressions in GGML_QUANT_SIZES are integer arithmetic on QK_K only."""
    import ast
    import re as _re
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.environ.get("LLAMA_OPTIMIZER_GGUF_CONSTANTS") or os.path.join(here, "..", "..", "..", "gguf-py", "gguf", "constants.py")
    txt = open(path).read()
    enum = txt[txt.index("class GGMLQuantizationType"):]
    enum = enum[:enum.index("\nclass ", 10)]
    ids = {m.group(1): int(m.group(2)) for m in _re.finditer(r"^\s+(\w+)\s*=\s*(\d+)", enum, _re.M)}
    qk = int(_re.search(r"^QK_K\s*=\s*(\d+)", txt, _re.M).group(1))
    sizes = txt[txt.index("GGML_QUANT_SIZES"):]
    sizes = sizes[:sizes.index("\n}") + 2]
    out = {}
    for m in _re.finditer(r"GGMLQuantizationType\.(\w+):\s*\(([^)]*)\)", sizes):
        name, expr = m.group(1), m.group(2).replace("QK_K", str(qk))
        tree = ast.parse("(" + expr + ")", mode="eval")
        for node in ast.walk(tree):          # integers and + - * // only
            if not isinstance(node, (ast.Expression, ast.Tuple, ast.BinOp, ast.Constant, ast.Add, ast.Sub, ast.Mult,
                                     ast.FloorDiv, ast.Load)):
                raise ValueError("unexpected expression in GGML_QUANT_SIZES: " + expr)
        blk, nbytes = eval(compile(tree, "<sizes>", "eval"), {"__builtins__": {}}, {})
        if name in ids:
            out[ids[name]] = (name, blk, nbytes)
    return out


GGML_TYPES = _load_types()
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SHORT_ARRAY = 512      # arrays up to this many elements are kept; longer ones become {"type", "n"}


def type_name(t):
    return GGML_TYPES.get(t, ("type%d" % t, 0, 0))[0]


def tensor_bytes(dims, t):
    info = GGML_TYPES.get(t)
    if not info or not info[1]:
        return None
    n = 1
    for d in dims:
        n *= d
    return n // info[1] * info[2]


class LocalSource:
    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self.f = open(path, "rb")
        self.fetched = 0

    def read_at(self, off, n):
        self.f.seek(off)
        b = self.f.read(n)
        self.fetched += len(b)
        return b

    def close(self):
        self.f.close()


class Reader:
    """Sequential reader over a source with read_at(offset, n), buffering in chunks."""

    def __init__(self, src, chunk=256 << 10):
        self.src, self.chunk = src, chunk
        self.pos, self.base, self.buf = 0, 0, b""

    def _fill(self, n):
        if self.pos < self.base or self.pos > self.base + len(self.buf):
            self.base, self.buf = self.pos, b""
        while self.pos + n > self.base + len(self.buf):
            want = max(self.chunk, n)
            start = self.base + len(self.buf)
            if self.src.size is not None:
                want = min(want, self.src.size - start)
                if want <= 0:
                    raise EOFError("read past end of file")
            b = self.src.read_at(start, want)
            if not b:
                raise EOFError("empty read")
            self.buf += b
            if len(self.buf) > (8 << 20):          # keep the buffer small on long sequential reads
                drop = self.pos - self.base
                self.buf = self.buf[drop:]
                self.base += drop

    def read(self, n):
        self._fill(n)
        o = self.pos - self.base
        self.pos += n
        return self.buf[o:o + n]

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        n = self.u("Q")
        if n > (64 << 20):
            raise ValueError("implausible string length %d at %d" % (n, self.pos))
        return self.read(n).decode("utf-8", "replace")


def _plausible_key(r):
    """After a skip: does the next item look like a GGUF metadata key?"""
    save = r.pos
    try:
        n = r.u("Q")
        if not 1 <= n <= 256:
            return False
        k = r.read(n)
        return all(c in b"abcdefghijklmnopqrstuvwxyz0123456789_.-" for c in k)
    except (EOFError, struct.error):
        return False
    finally:
        r.pos = save


def read_header(src, skip_cache=None, keep_template=False, chunk=256 << 10):
    """Parse one GGUF (or one shard). Returns dict(version, n_tensors, kv, tensors, data_start, file_size, fetched).
    skip_cache: dict persisted by the caller, maps 'key|n|sha1(first 4 KiB)' -> array byte length."""
    r = Reader(src, chunk)
    if r.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    ver, n_t, n_kv = r.u("I"), r.u("Q"), r.u("Q")
    kv = {}
    for i in range(n_kv):
        key = r.string()
        t = r.u("I")
        if t == 9:
            et, n = r.u("I"), r.u("Q")
            if et in SCALAR and n <= SHORT_ARRAY:
                kv[key] = [r.u(SCALAR[et]) for _ in range(n)]
            elif et in SCALAR:
                r.pos += n * struct.calcsize("<" + SCALAR[et])
                kv[key] = {"array_type": et, "n": n}
            elif et == 8 and n <= 64:
                kv[key] = [r.string() for _ in range(n)]
            elif et == 8:
                start = r.pos
                head = r.read(min(4096, (src.size or start + 4096) - start))
                r.pos = start
                ck = "%s|%d|%s" % (key, n, hashlib.sha1(head).hexdigest()[:16])
                skipped = False
                if skip_cache is not None and ck in skip_cache:
                    r.pos = start + skip_cache[ck]
                    if i == n_kv - 1 or _plausible_key(r):
                        skipped = True
                    else:
                        r.pos = start
                if not skipped:
                    for _ in range(n):
                        L = r.u("Q")
                        r.pos += L
                    if skip_cache is not None:
                        skip_cache[ck] = r.pos - start
                kv[key] = {"array_type": 8, "n": n}
            else:
                raise ValueError("nested array in %s" % key)
        elif t == 8:
            v = r.string()
            if key == "tokenizer.chat_template" and not keep_template:
                v = {"chars": len(v), "mentions_tools": "tool" in v}
            kv[key] = v
        elif t in SCALAR:
            kv[key] = r.u(SCALAR[t])
        else:
            raise ValueError("unknown GGUF value type %d for %s" % (t, key))
    tensors = []
    for _ in range(n_t):
        name = r.string()
        nd = r.u("I")
        dims = [r.u("Q") for _ in range(nd)]
        t = r.u("I")
        off = r.u("Q")
        tensors.append([name, dims, t, off])
    align = kv.get("general.alignment", 32) if isinstance(kv.get("general.alignment", 32), int) else 32
    data_start = (r.pos + align - 1) // align * align
    size = src.size
    # byte sizes: from the type table when known, else from offset differences
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    for j, i in enumerate(order):
        name, dims, t, off = tensors[i]
        b = tensor_bytes(dims, t)
        if b is None:
            end = tensors[order[j + 1]][3] if j + 1 < len(order) else ((size or 0) - data_start)
            b = end - off
        tensors[i].append(b)
    return {"version": ver, "n_tensors": n_t, "kv": kv, "tensors": tensors, "data_start": data_start,
            "file_size": size, "fetched": getattr(src, "fetched", None)}


def read_local(path, skip_cache=None):
    src = LocalSource(path)
    try:
        return read_header(src, skip_cache)
    finally:
        src.close()


def shard_paths(path):
    """For model-00001-of-00003.gguf return all shard paths that exist (local split GGUFs)."""
    import re
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(2))
    return [path[:m.start()] + "-%05d-of-%05d.gguf" % (i, n) for i in range(1, n + 1)]


def merge_shards(headers):
    """One logical header from shards: KV from shard 1, tensors from all."""
    first = headers[0]
    out = dict(first)
    out["tensors"] = [t + [i] for i, h in enumerate(headers) for t in h["tensors"]]
    out["file_size"] = sum(h["file_size"] or 0 for h in headers)
    out["fetched"] = sum(h.get("fetched") or 0 for h in headers)
    out["shards"] = len(headers)
    # each shard's own header length and size: a header-only copy of a split model needs one file per shard
    out["shard_files"] = [{"data_start": h["data_start"], "file_size": h["file_size"]} for h in headers]
    return out


def load_skip_cache(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_skip_cache(path, cache):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, path)
