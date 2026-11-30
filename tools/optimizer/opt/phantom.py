"""Phantom GGUF: a file with the real header (all metadata, tokenizer included, copied byte for byte from the real
file, local or remote via range reads) and the real tensor table, whose tensor data is tiled from a small sample of
REAL blocks of the same type (a few MiB per type, read with range requests). llama.cpp loads and runs it like the
real model, so speed can be measured without downloading the weights.

Why real blocks and not a constant pattern: data values change power draw (bit toggles), and a power-limited GPU then
runs at other clocks, so a constant fill does not run at the real file's speed. Tiled real blocks are valid by
construction (no NaN/Inf scales, any quant type) and keep the entropy of real weights; the tile period (MiBs) is far
beyond any hardware compression window. step validate-phantom measures the remaining difference on downloaded models.
Integer tensors (may hold indices) are zero-filled.

What a phantom measures and what it does not:
  * dense models: kernel time does not depend on weight values, so prompt and decode speed are representative;
  * MoE: the router sees constant weights and always picks the same experts, so expert-cache and routing effects
    are not representative;
  * drafting acceptance and output quality are meaningless (the model outputs garbage).
The file costs local disk equal to the model size; the caller checks free space and deletes it after measuring.
"""
import os
import shutil

from .common import log
from .gguf import GGML_TYPES

INT_TYPES = {24, 25, 26, 27}       # I8, I16, I32, I64
CHUNK = 64 << 20
SAMPLE = 4 << 20                   # bytes of real data sampled per tensor type


def sample_blocks(src, header, sample_bytes=SAMPLE):
    """{type id: bytes} - real data from the largest tensor of each type, cut to whole blocks."""
    by_type = {}
    for t in header["tensors"]:
        name, dims, ty, off, nbytes = t[:5]
        if ty in INT_TYPES:
            continue
        if ty not in by_type or nbytes > by_type[ty][4]:
            by_type[ty] = t
    out = {}
    for ty, t in by_type.items():
        info = GGML_TYPES.get(ty)
        blk = info[2] if info and info[2] else 1
        n = min(t[4], sample_bytes) // blk * blk
        if n <= 0:
            n = t[4]
        out[ty] = src.read_at(header["data_start"] + t[3], n)
    return out


def header_bytes(src, data_start):
    out, off = [], 0
    while off < data_start:
        n = min(8 << 20, data_start - off)
        b = src.read_at(off, n)
        if not b:
            raise IOError("short read of the header at %d" % off)
        out.append(b)
        off += len(b)
    return b"".join(out)[:data_start]


def keep_free_bytes(cfg):
    """Free disk that must remain while a phantom exists: the floor plus the phantom reserve (config keys)."""
    floor, reserve = cfg.get("disk_floor_gib"), cfg.get("phantom_reserve_gib")
    if floor is None or reserve is None:
        raise SystemExit("config disk_floor_gib and phantom_reserve_gib must be set")
    return int((float(floor) + float(reserve)) * 2 ** 30)


def fits_disk(path, size, cfg):
    """(ok, free_bytes, keep_bytes): may a phantom of this size be written next to path? The phantom may be as large
    as the model file as long as free disk stays above the floor plus the reserve."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    free = shutil.disk_usage(d).free
    keep = keep_free_bytes(cfg)
    return free - size >= keep, free, keep


def write_phantom(src, header, out_path, cfg):
    """Write one phantom shard. header: opt.gguf.read_header() of the same file (with tensor sizes). Refuses when free
    disk would drop below the floor plus the reserve; the caller deletes the file right after measuring."""
    size = header["file_size"]
    ok, free, keep = fits_disk(out_path, size, cfg)
    if not ok:
        raise SystemExit("not enough free disk for a %.1f GiB phantom (%.1f GiB free, %.1f GiB must stay free: "
                         "disk_floor_gib + phantom_reserve_gib)" % (size / 2 ** 30, free / 2 ** 30, keep / 2 ** 30))
    hb = header_bytes(src, header["data_start"])
    samples = sample_blocks(src, header)
    tiles = {ty: (b * (CHUNK // len(b) + 1))[:CHUNK // len(b) * len(b) or len(b)] for ty, b in samples.items() if b}
    pat00 = b"\x00" * CHUNK
    order = sorted(header["tensors"], key=lambda t: t[3])
    tmp = out_path + ".partial"
    with open(tmp, "wb") as f:
        f.write(hb)
        for name, dims, ty, off, nbytes in [t[:5] for t in order]:
            want = header["data_start"] + off
            pos = f.tell()
            if pos < want:
                f.write(b"\x00" * (want - pos))           # alignment padding between tensors
            pat = tiles.get(ty, pat00)
            left = nbytes
            while left > 0:
                k = min(left, len(pat))
                f.write(pat[:k])
                left -= k
        pos = f.tell()
        if pos < size:
            f.write(b"\x00" * (size - pos))
    os.replace(tmp, out_path)
    log("phantom written: %s (%.2f GiB)" % (out_path, size / 2 ** 30))
    return {"path": out_path, "bytes": size, "tensors": len(order), "fill": "tiled real blocks",
            "sampled_bytes": sum(len(b) for b in samples.values()), "types_sampled": len(samples)}


def check_types_known(header):
    unknown = sorted({t[2] for t in header["tensors"] if t[2] not in GGML_TYPES})
    return unknown
