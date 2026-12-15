"""Synthetic GGUF: the real header (metadata, tokenizer and tensor table, byte for byte) with tensor data made of random
but valid blocks, so speed can be measured on this machine without the weights or any range read of them.

Blocks per tensor type come from ggml's own quantizer (ggml_quantize_chunk in the build's libggml-base) applied to
random normal values, so every block is valid by construction (finite scales, any quant type the build can quantize).
Each type is quantized in a child process: a type ggml cannot quantize aborts that child only. A pool of a few MiB
per type is tiled through the tensors of that type, as the phantom writer does with real blocks (opt.phantom).

Compared with a phantom (real blocks):
  * kernel time does not depend on weight values, and random data keeps the bit toggling (power) of real weights;
  * MoE: the router has random weights, so tokens spread over the experts about uniformly (real routing is skewed);
  * float tensors get values by role (FLOAT_ROLES), not one pool: a recurrent decay must be negative and a router must
    have no common term, or activations overflow to inf/NaN within a few hundred tokens and every token then picks the
    same experts (found 2026-12-13 on Qwen4: the decode never touched the experts paged out of RAM, so it measured
    3x too fast);
  * row-lookup tables named in `holes` (e.g. Qwen4's 20B n-gram table, read lazily a few rows per token) are left as
    holes in a sparse file: no disk, they read as zeros;
  * output quality and drafting acceptance are meaningless.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import zlib

from .common import log
from .gguf import GGML_TYPES
from .phantom import CHUNK, fits_disk, header_bytes

F32, F16, BF16 = 0, 1, 30
INT_TYPES = {24, 25, 26, 27}
POOL = 4 << 20

_CHILD = r'''
import ctypes, json, sys
import numpy as np
lib_path, ty, nbytes, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
role = sys.argv[6] if len(sys.argv) > 6 else ""
rng = np.random.default_rng(seed)
ROLES = {
    "decay": lambda n: -rng.uniform(1.0, 16.0, n),
    "dt_bias": lambda n: rng.uniform(-6.9, -2.3, n),
    "conv": lambda n: rng.uniform(-0.5, 0.5, n),
    "router": lambda n: rng.standard_normal(n) * 0.03,
    "small": lambda n: rng.standard_normal(n) * 0.02,
    "norm": lambda n: 1.0 + rng.standard_normal(n) * 0.1,
}
if ty in (0, 1, 30):
    n = max(1, nbytes // 4)
    if role:
        x = ROLES[role](n).astype(np.float32)
    elif ty == 0:
        # other F32 tensors are mostly norm weights: around 1 keeps activations from vanishing (CPU kernels slow down
        # a lot on denormals)
        x = ROLES["norm"](n).astype(np.float32)
    else:
        x = (rng.standard_normal(n) * 0.02).astype(np.float32)
    if ty == 0:
        b = x.tobytes()
    elif ty == 1:
        b = x.astype(np.float16).tobytes()
    else:
        b = (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    open(out, "wb").write(b[:nbytes])
    sys.exit(0)
g = ctypes.CDLL(lib_path)
g.ggml_blck_size.restype = ctypes.c_int64
g.ggml_blck_size.argtypes = [ctypes.c_int]
g.ggml_row_size.restype = ctypes.c_size_t
g.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
g.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
g.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
g.ggml_quantize_init.argtypes = [ctypes.c_int]
g.ggml_quantize_chunk.restype = ctypes.c_size_t
g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                  ctypes.c_int64, ctypes.c_void_p]
qk = g.ggml_blck_size(ty)
n_per_row = 4096 if 4096 % qk == 0 else qk * 32
row = g.ggml_row_size(ty, n_per_row)
nrows = max(1, nbytes // row)
src = (rng.standard_normal(nrows * n_per_row) * 0.02).astype(np.float32)
dst = ctypes.create_string_buffer(nrows * row)
imat = np.ones(n_per_row, dtype=np.float32) if g.ggml_quantize_requires_imatrix(ty) else None
g.ggml_quantize_init(ty)
n = g.ggml_quantize_chunk(ty, src.ctypes.data, dst, 0, nrows, n_per_row, None if imat is None else imat.ctypes.data)
if n != nrows * row:
    sys.exit("quantized %d bytes, expected %d" % (n, nrows * row))
open(out, "wb").write(dst.raw)
'''


def ggml_base_lib(bin_dir):
    """libggml-base of the build whose binaries run the measurement (an install's lib/ or a build tree's bin/)."""
    for d in (os.path.join(bin_dir, "..", "lib"), bin_dir, os.path.join(bin_dir, "..", "lib64")):
        p = os.path.join(d, "libggml-base.so")
        if os.path.exists(p):
            return os.path.realpath(p)
    raise SystemExit("libggml-base.so not found next to %s" % bin_dir)


# Float tensors by name: (pattern, role). The first match wins; unmatched F32 tensors are treated as norms and F16/BF16
# ones as matrices. What matters for speed is that activations stay finite and tokens spread over the experts:
#   decay    -U(1, 16)      the stored A of a recurrent layer is -exp(A_log); a positive one makes the state grow every
#                           token until it overflows
#   dt_bias  U(-6.9, -2.3)  softplus of it is 0.001-0.1, as dt biases are initialised
#   conv     U(-0.5, 0.5)   short depthwise kernels
#   router   N(0, 0.03)     no common term: the logits differ from token to token
#   small    N(0, 0.02)     biases, gate vectors
#   norm     1 + N(0, 0.1)
FLOAT_ROLES = [
    (r"\.ssm_a$", "decay"),
    (r"\.ssm_dt\.bias$", "dt_bias"),
    (r"conv1d\.weight$", "conv"),
    (r"\.ffn_gate_inp\.weight$", "router"),
    (r"\.ffn_gate_inp_shexp\.weight$", "small"),
    (r"\.bias$", "small"),
    (r"norm", "norm"),
]
FLOAT_TYPES = (F32, F16, BF16)


def float_role(name, ty):
    """The FLOAT_ROLES role of a float tensor, or None (its type's pool)."""
    if ty not in FLOAT_TYPES:
        return None
    for pat, role in FLOAT_ROLES:
        if re.search(pat, name):
            return role
    return None


def pool_key(name, ty):
    """The pool a tensor is tiled from: (type, role) for a float tensor with a role, else the type id."""
    role = float_role(name, ty)
    return (ty, role) if role else ty


def pools(bin_dir, types, nbytes=POOL, seed=1234, tensors=()):
    """{type id or (type, role): bytes}: random valid blocks per type (integer types are left out: they are
    zero-filled), plus one pool per float role among the (name, type) pairs in tensors."""
    lib = ggml_base_lib(bin_dir)
    out, failed = {}, {}
    keys = sorted({ty for ty in types if ty not in INT_TYPES}, key=str)
    keys += sorted({pool_key(n, ty) for n, ty in tensors} - set(keys) - INT_TYPES, key=str)
    with tempfile.TemporaryDirectory() as td:
        for i, key in enumerate(keys):
            ty, role = key if isinstance(key, tuple) else (key, "")
            fn = os.path.join(td, "%d.bin" % i)
            r = subprocess.run([sys.executable, "-I", "-c", _CHILD, lib, str(ty), str(nbytes), str(seed + ty + i), fn, role],
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not os.path.exists(fn):
                failed[ty] = (r.stderr or r.stdout or "rc %d" % r.returncode).strip()[-300:]
                continue
            out[key] = open(fn, "rb").read()
    if failed:
        names = {ty: (GGML_TYPES.get(ty) or ("type %d" % ty,))[0] for ty in failed}
        raise SystemExit("ggml could not make random blocks for: %s" % json.dumps({names[t]: m for t, m in failed.items()}))
    return out


def shard_headers(h):
    """Per-shard {data_start, file_size, tensors} from a merged header (opt.gguf.merge_shards) or a single one."""
    if not h.get("shard_files"):
        return [{"data_start": h["data_start"], "file_size": h["file_size"], "tensors": [t[:5] for t in h["tensors"]]}]
    out = []
    for i, sf in enumerate(h["shard_files"]):
        out.append({"data_start": sf["data_start"], "file_size": sf["file_size"],
                    "tensors": [t[:5] for t in h["tensors"] if (t[5] if len(t) > 5 else 0) == i]})
    return out


def _segments(shard, hb, tiles, holes):
    """(start, end, kind, payload, phase) of the file in offset order: the header, every tensor tiled from its pool
    (pool_key), and gaps (padding, holes, integer tensors) as None. A tensor with a float role starts at a phase taken
    from its name, so tensors of one role (e.g. the routers of all layers) differ."""
    segs = [(0, len(hb), "bytes", hb, 0)]
    for name, dims, ty, off, nbytes in sorted(shard["tensors"], key=lambda t: t[3]):
        a = shard["data_start"] + off
        key = pool_key(name, ty)
        pat = tiles.get(key, tiles.get(ty))
        if name not in holes and pat is not None and nbytes > 0:
            phase = 0
            if isinstance(key, tuple) and key in tiles:
                esz = 4 if ty == F32 else 2
                phase = zlib.crc32(name.encode()) % (POOL // esz) * esz
            segs.append((a, a + nbytes, "tile", pat, phase))
    return segs


WINDOW = 64 << 20


def write_synthetic(src, shard, out_path, cfg, pool, holes=()):
    """One synthetic shard: the real header from src (read_at), then every tensor tiled from pool[type]; tensors named
    in holes, integer tensors and the padding stay zero, and 64 MiB windows that hold no data are left as holes.
    The windows are assembled in a page-aligned buffer and written with O_DIRECT (buffered writeback through an
    encrypted volume can be ten times slower); buffered writes are the fallback. Refuses when free disk would drop
    below the floor plus the reserve."""
    import mmap
    holes = set(holes)
    written = sum(t[4] for t in shard["tensors"] if t[0] not in holes)
    ok, free, keep = fits_disk(out_path, written, cfg)
    if not ok:
        raise SystemExit("not enough free disk for a %.1f GiB synthetic file (%.1f GiB free, %.1f GiB must stay free)"
                         % (written / 2 ** 30, free / 2 ** 30, keep / 2 ** 30))
    hb = header_bytes(src, shard["data_start"])
    tiles = {ty: memoryview((b * (CHUNK // len(b) + 1))[:max(len(b), CHUNK // len(b) * len(b))]) for ty, b in pool.items() if b}
    segs = _segments(shard, hb, tiles, holes)
    size = shard["file_size"]
    tmp = out_path + ".partial"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(tmp):
        os.remove(tmp)
    direct = True
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | getattr(os, "O_DIRECT", 0), 0o660)
    except OSError:
        direct, fd = False, os.open(tmp, os.O_WRONLY | os.O_CREAT, 0o660)
    buf = mmap.mmap(-1, WINDOW)
    zero = bytes(WINDOW)
    si = 0
    try:
        for w in range(0, size, WINDOW):
            we = min(size, w + WINDOW)
            while si < len(segs) and segs[si][1] <= w:
                si += 1
            j, filled = si, False
            buf[:] = zero
            while j < len(segs) and segs[j][0] < we:
                a, e, kind, payload, phase = segs[j]
                lo, hi = max(a, w), min(e, we)
                if kind == "bytes":
                    buf[lo - w:hi - w] = payload[lo - a:hi - a]
                else:
                    L, pos = len(payload), lo
                    while pos < hi:
                        k = (pos - a + phase) % L
                        n = min(hi - pos, L - k)
                        buf[pos - w:pos - w + n] = payload[k:k + n]
                        pos += n
                filled = True
                j += 1
            if not filled:
                continue
            n = we - w
            if direct:
                n = (n + 4095) // 4096 * 4096
            os.pwrite(fd, memoryview(buf)[:n] if n < WINDOW else buf, w)
        os.ftruncate(fd, size)
    finally:
        os.close(fd)
        buf.close()
    os.replace(tmp, out_path)
    how = ", O_DIRECT" if direct else ""
    log("synthetic shard written: %s (%.2f GiB, %.2f GiB of data%s)" % (out_path, size / 2 ** 30, written / 2 ** 30, how))
    return {"path": out_path, "bytes": size, "data_bytes": written, "holes": sorted(holes), "o_direct": direct}


def preread(paths, chunk=64 << 20):
    """Read files once so their pages are in the page cache before measuring (the expert pages a CPU placement maps)."""
    total = 0
    for p in paths:
        with open(p, "rb", buffering=0) as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                total += len(b)
    return total


class LocalSource:
    """A local file as a read_at source (the header-only sparse files of the models step hold the real headers)."""

    def __init__(self, path):
        self.path = path

    def read_at(self, off, n):
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(n)
