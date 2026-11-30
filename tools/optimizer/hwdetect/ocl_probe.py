#!/usr/bin/env python3
"""OpenCL zero-copy probe for integrated GPUs (standard library only, ctypes).

Answers one question for the planner: can this iGPU read weights that live in ordinary process memory (the pages
of a mmap'd GGUF, or malloc'd expert arenas) without a copy, and how fast? It also measures how the iGPU's read
rate changes while the CPU saturates the RAM bus (--contention).

For every GPU-type OpenCL device with CL_DEVICE_HOST_UNIFIED_MEMORY (integrated GPUs):
  1. allocate a page-aligned host buffer (mmap), fill it;
  2. clCreateBuffer(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR) on it: zero-copy on Intel/AMD iGPUs when the pointer is
     page aligned and the size is a multiple of 64 bytes (vendor docs; the probe records whether the map/unmap
     round trip returns the same pointer, which is the practical zero-copy test);
  3. run a streaming read-reduce kernel and an int8 dot kernel over it, timed with OpenCL profiling events;
  4. report GB/s and GOPS; also the kernel launch + completion latency of an empty kernel.

Usage: python3 -I ocl_probe.py [--mib 512] [--contention "path/to/ramread 2048"] [--all-devices]
Output: one JSON object. Never writes files.
"""
import argparse
import ctypes
import json
import mmap
import platform
import statistics
import subprocess
import sys
import time

CL_DEVICE_TYPE_GPU = 4
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
CL_MEM_READ_ONLY = 1 << 2
CL_MEM_USE_HOST_PTR = 1 << 3
CL_MEM_ALLOC_HOST_PTR = 1 << 4
CL_QUEUE_PROFILING_ENABLE = 1 << 1
CL_PROFILING_COMMAND_START = 0x1282
CL_PROFILING_COMMAND_END = 0x1283
CL_MAP_READ = 1
CL_PROGRAM_BUILD_LOG = 0x1183
CL_DEVICE_NAME = 0x102B
CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035
CL_DEVICE_TYPE = 0x1000
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_EXTENSIONS = 0x1030

KERNELS = rb"""
__kernel void stream_read(__global const uint4 *p, const ulong n, __global uint *out) {
    uint4 acc = (uint4)(0);
    for (ulong i = get_global_id(0); i < n; i += get_global_size(0)) { uint4 v = p[i]; acc ^= v; }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
}
__kernel void int8_dot(__global const uchar4 *a, __global const char4 *b, const ulong n, __global int *out) {
    int acc = 0;
    for (ulong i = get_global_id(0); i < n; i += get_global_size(0)) {
        uchar4 x = a[i]; char4 y = b[i];
        acc += (int)x.s0 * y.s0 + (int)x.s1 * y.s1 + (int)x.s2 * y.s2 + (int)x.s3 * y.s3;
    }
    if (acc == 0x7fffffff) out[0] = acc;
}
__kernel void empty(__global int *out) { if (get_global_id(0) == 0xffffffff) out[0] = 1; }
"""


def info_str(lib, dev, code):
    buf = ctypes.create_string_buffer(16384)
    lib.clGetDeviceInfo(ctypes.c_void_p(dev), code, 16384, buf, None)
    return buf.value.decode(errors="replace")


def info_u(lib, dev, code, ctype=ctypes.c_uint32):
    v = ctype()
    lib.clGetDeviceInfo(ctypes.c_void_p(dev), code, ctypes.sizeof(v), ctypes.byref(v), None)
    return v.value


def event_ns(lib, ev):
    s, e = ctypes.c_uint64(), ctypes.c_uint64()
    lib.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, ctypes.byref(s), None)
    lib.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, ctypes.byref(e), None)
    lib.clReleaseEvent(ev)
    return e.value - s.value


def probe_device(lib, dev, mib, reps):
    rec = {"name": info_str(lib, dev, CL_DEVICE_NAME), "compute_units": info_u(lib, dev, CL_DEVICE_MAX_COMPUTE_UNITS),
           "host_unified_memory": bool(info_u(lib, dev, CL_DEVICE_HOST_UNIFIED_MEMORY))}
    err = ctypes.c_int()
    devs = (ctypes.c_void_p * 1)(dev)
    ctx = lib.clCreateContext(None, 1, devs, None, None, ctypes.byref(err))
    if err.value != 0:
        rec["error"] = f"clCreateContext {err.value}"
        return rec
    props = (ctypes.c_int64 * 3)(0x1093, CL_QUEUE_PROFILING_ENABLE, 0)  # CL_QUEUE_PROPERTIES
    q = lib.clCreateCommandQueueWithProperties(ctx, dev, props, ctypes.byref(err))
    if err.value != 0:
        q = lib.clCreateCommandQueue(ctx, dev, ctypes.c_uint64(CL_QUEUE_PROFILING_ENABLE), ctypes.byref(err))
    src = ctypes.c_char_p(KERNELS)
    lens = (ctypes.c_size_t * 1)(len(KERNELS))
    prog = lib.clCreateProgramWithSource(ctx, 1, ctypes.byref(src), lens, ctypes.byref(err))
    rc = lib.clBuildProgram(prog, 1, devs, b"-cl-std=CL2.0", None, None)
    if rc != 0:
        log = ctypes.create_string_buffer(65536)
        lib.clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 65536, log, None)
        rec["error"] = f"build failed {rc}: {log.value.decode(errors='replace')[:500]}"
        return rec
    nbytes = mib << 20
    host = mmap.mmap(-1, nbytes)  # page-aligned anonymous memory, as a mmap'd GGUF would be
    host.write(bytes(range(256)) * (nbytes // 256))
    hp = ctypes.c_void_p.from_buffer(host) if False else None
    addr = ctypes.addressof(ctypes.c_char.from_buffer(host))
    buf = lib.clCreateBuffer(ctx, ctypes.c_uint64(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR), ctypes.c_size_t(nbytes), ctypes.c_void_p(addr), ctypes.byref(err))
    rec["use_host_ptr_create"] = {"ok": err.value == 0, "rc": err.value}
    if err.value != 0:
        return rec
    # practical zero-copy test: mapping the buffer must give back the original pointer
    mapped = lib.clEnqueueMapBuffer(q, buf, 1, ctypes.c_uint64(CL_MAP_READ), ctypes.c_size_t(0), ctypes.c_size_t(4096), 0, None, None, ctypes.byref(err))
    rec["map_returns_same_pointer"] = (err.value == 0 and mapped == addr)
    if err.value == 0:
        lib.clEnqueueUnmapMemObject(q, buf, ctypes.c_void_p(mapped), 0, None, None)
    lib.clFinish(q)
    out = lib.clCreateBuffer(ctx, ctypes.c_uint64(0), ctypes.c_size_t(64), None, ctypes.byref(err))
    cu = rec["compute_units"]
    gsize = ctypes.c_size_t(cu * 8 * 256)
    lsize = ctypes.c_size_t(256)
    ev = ctypes.c_void_p()
    # empty kernel latency (launch + completion as seen by the host)
    k0 = lib.clCreateKernel(prog, b"empty", ctypes.byref(err))
    lib.clSetKernelArg(k0, 0, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(out)))
    lat = []
    for _ in range(50):
        t = time.perf_counter()
        lib.clEnqueueNDRangeKernel(q, k0, 1, None, ctypes.byref(ctypes.c_size_t(256)), ctypes.byref(lsize), 0, None, None)
        lib.clFinish(q)
        lat.append(time.perf_counter() - t)
    rec["empty_kernel_roundtrip_us_median"] = round(statistics.median(lat) * 1e6, 1)
    # streaming read over the host-pointer buffer
    k1 = lib.clCreateKernel(prog, b"stream_read", ctypes.byref(err))
    n16 = ctypes.c_uint64(nbytes // 16)
    lib.clSetKernelArg(k1, 0, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(buf)))
    lib.clSetKernelArg(k1, 1, 8, ctypes.byref(n16))
    lib.clSetKernelArg(k1, 2, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(out)))
    gb = []
    wall = []
    for _ in range(reps):
        t = time.perf_counter()
        lib.clEnqueueNDRangeKernel(q, k1, 1, None, ctypes.byref(gsize), ctypes.byref(lsize), 0, None, ctypes.byref(ev))
        lib.clFinish(q)
        wall.append(time.perf_counter() - t)
        gb.append(nbytes / event_ns(lib, ev.value))
    gb.sort()
    rec["host_ptr_read_gbps_median"] = round(gb[len(gb) // 2], 1)
    rec["host_ptr_read_gbps_max"] = round(gb[-1], 1)
    rec["host_ptr_read_wall_gbps_median"] = round(nbytes / statistics.median(wall) / 1e9, 1)
    # int8 dot over two host-pointer buffers (first half x second half of the same buffer)
    k2 = lib.clCreateKernel(prog, b"int8_dot", ctypes.byref(err))
    sub_n = ctypes.c_uint64(nbytes // 8)  # uchar4 count per half
    half = lib.clCreateBuffer(ctx, ctypes.c_uint64(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR), ctypes.c_size_t(nbytes // 2), ctypes.c_void_p(addr), ctypes.byref(err))
    half2 = lib.clCreateBuffer(ctx, ctypes.c_uint64(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR), ctypes.c_size_t(nbytes // 2), ctypes.c_void_p(addr + nbytes // 2), ctypes.byref(err))
    lib.clSetKernelArg(k2, 0, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(half)))
    lib.clSetKernelArg(k2, 1, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(half2)))
    lib.clSetKernelArg(k2, 2, 8, ctypes.byref(sub_n))
    lib.clSetKernelArg(k2, 3, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(out)))
    gops = []
    for _ in range(reps):
        lib.clEnqueueNDRangeKernel(q, k2, 1, None, ctypes.byref(gsize), ctypes.byref(lsize), 0, None, ctypes.byref(ev))
        lib.clFinish(q)
        ns = event_ns(lib, ev.value)
        gops.append(2.0 * (nbytes // 2) / ns)  # 1 MAC per byte pair = 2 ops; bytes//2 pairs
    gops.sort()
    rec["host_ptr_int8_dot_gops_median"] = round(gops[len(gops) // 2], 1)
    rec["host_ptr_int8_dot_read_gbps_median"] = round(gops[len(gops) // 2], 1)  # 1 byte read per op
    # device-allocated buffer for comparison (copy-in once, then read): is zero-copy slower than a device copy?
    dbuf = lib.clCreateBuffer(ctx, ctypes.c_uint64(CL_MEM_READ_ONLY), ctypes.c_size_t(nbytes), None, ctypes.byref(err))
    if err.value == 0:
        lib.clEnqueueWriteBuffer(q, dbuf, 1, ctypes.c_size_t(0), ctypes.c_size_t(nbytes), ctypes.c_void_p(addr), 0, None, None)
        lib.clFinish(q)
        lib.clSetKernelArg(k1, 0, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(ctypes.c_void_p(dbuf)))
        gb = []
        for _ in range(reps):
            lib.clEnqueueNDRangeKernel(q, k1, 1, None, ctypes.byref(gsize), ctypes.byref(lsize), 0, None, ctypes.byref(ev))
            lib.clFinish(q)
            gb.append(nbytes / event_ns(lib, ev.value))
        gb.sort()
        rec["device_buffer_read_gbps_median"] = round(gb[len(gb) // 2], 1)
        lib.clReleaseMemObject(dbuf)
    for o in (buf, half, half2, out):
        lib.clReleaseMemObject(o)
    lib.clReleaseProgram(prog)
    lib.clReleaseCommandQueue(q)
    lib.clReleaseContext(ctx)
    host.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=512)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--contention", default="", help="command to run concurrently, e.g. '<bench-dir>/ramread 4096'")
    ap.add_argument("--all-devices", action="store_true", help="also probe discrete GPUs and CPUs (host-ptr reads there go over PCIe or are plain CPU)")
    args = ap.parse_args()
    res = {"devices": [], "errors": []}
    names = ["OpenCL.dll"] if platform.system() == "Windows" else ["libOpenCL.so.1", "libOpenCL.so"]
    lib = None
    for n in names:
        try:
            lib = ctypes.CDLL(n)
            break
        except OSError:
            continue
    if lib is None:
        res["errors"].append("libOpenCL not found")
        json.dump(res, sys.stdout, indent=1)
        return
    for fn in ("clCreateContext", "clCreateCommandQueueWithProperties", "clCreateCommandQueue", "clCreateProgramWithSource", "clCreateKernel", "clCreateBuffer", "clEnqueueMapBuffer"):
        getattr(lib, fn).restype = ctypes.c_void_p
    proc = None
    if args.contention:
        proc = subprocess.Popen(args.contention.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res["contention"] = args.contention
        time.sleep(0.5)
    try:
        n = ctypes.c_uint32(0)
        lib.clGetPlatformIDs(0, None, ctypes.byref(n))
        plats = (ctypes.c_void_p * max(1, n.value))()
        lib.clGetPlatformIDs(n.value, plats, None)
        for p in plats[: n.value]:
            nd = ctypes.c_uint32(0)
            if lib.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_uint64(CL_DEVICE_TYPE_ALL), 0, None, ctypes.byref(nd)) != 0:
                continue
            devs = (ctypes.c_void_p * nd.value)()
            lib.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_uint64(CL_DEVICE_TYPE_ALL), nd.value, devs, None)
            for d in devs:
                typ = info_u(lib, d, CL_DEVICE_TYPE, ctypes.c_uint64)
                unified = bool(info_u(lib, d, CL_DEVICE_HOST_UNIFIED_MEMORY))
                if not args.all_devices and not (typ == CL_DEVICE_TYPE_GPU and unified):
                    res["devices"].append({"name": info_str(lib, d, CL_DEVICE_NAME), "skipped": "not an integrated GPU (use --all-devices)"})
                    continue
                try:
                    res["devices"].append(probe_device(lib, d, args.mib, args.reps))
                except Exception as e:  # noqa: BLE001
                    res["devices"].append({"name": info_str(lib, d, CL_DEVICE_NAME), "error": f"{type(e).__name__}: {e}"})
    finally:
        if proc is not None:
            proc.kill()
    json.dump(res, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
