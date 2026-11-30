#!/usr/bin/env python3
"""OpenVINO probe for Intel NPU / iGPU / CPU: device properties and optional micro-benchmarks with synthetic tensors.

Runs with a Python that has the `openvino` wheel (for example a venv made for it).
hwdetect.py starts it as a subprocess and merges its JSON into the machine profile. It never loads model weights:
every tensor is random and generated in memory. Read-only on the system; it only writes to stdout (and OpenVINO's
own compile cache if OV_CACHE_DIR is set, which hwdetect points into its scratch dir).

Usage:
  python3 -I ov_probe.py                      properties of every OpenVINO device
  python3 -I ov_probe.py --bench quick        plus matmul micro-benchmarks at expert-like shapes (about 1-3 min)
  python3 -I ov_probe.py --bench full         more shapes and repetitions
  python3 -I ov_probe.py --devices NPU,GPU    restrict the devices
  python3 -I ov_probe.py --contention PATH    run PATH (e.g. <bench-dir>/ramread) while benchmarking, to see how the
                                              NPU/iGPU slow down when the CPU saturates the shared RAM bus
Output: one JSON object.

What the benchmarks measure (per device, per shape):
  * compile time of a static-shape model (NPU and GPU need static shapes; cached later by OpenVINO);
  * latency of a weight-as-Constant matmul with int8 per-row or int4 group-128 compressed weights (the layout the
    OpenVINO NPU plugin uses for GGUF Q4_0-like weights), for M = 1, 8, 32, 256 rows;
  * latency of a matmul whose quantized weights are an *input* (weights-as-Parameter), bound from host memory each
    call. This is the "generic expert kernel" an MoE co-processor needs: one compiled graph, any expert's weights
    bound per call, no copy of the weights into the device. Reported as effective bytes/s of weights consumed;
  * tiny-graph launch latency (a [1,16] add) and infer round trip, for the launch/sync overhead of the cost model;
  * whether remote/host tensors (Level Zero host memory, USM host) can be created and bound (zero-copy path).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

PROPS = [
    "FULL_DEVICE_NAME", "DEVICE_TYPE", "DEVICE_ARCHITECTURE", "OPTIMIZATION_CAPABILITIES", "AVAILABLE_DEVICES",
    "RANGE_FOR_ASYNC_INFER_REQUESTS", "RANGE_FOR_STREAMS", "DEVICE_UUID", "DEVICE_PCI_INFO", "DEVICE_GOPS",
    "DEVICE_THERMAL", "DEVICE_LUID", "GPU_DEVICE_TOTAL_MEM_SIZE", "GPU_UARCH_VERSION", "GPU_EXECUTION_UNITS_COUNT",
    "GPU_MEMORY_STATISTICS", "GPU_HOST_TASK_PRIORITY", "INFERENCE_PRECISION_HINT", "NPU_DEVICE_ALLOC_MEM_SIZE",
    "NPU_DEVICE_TOTAL_MEM_SIZE", "NPU_DRIVER_VERSION", "NPU_COMPILER_VERSION", "NPU_COMPILER_TYPE", "NPU_PLATFORM",
    "NPU_MAX_TILES", "NPU_TILES", "NPU_BYPASS_UMD_CACHING", "NPU_TURBO", "CACHING_PROPERTIES", "NUM_STREAMS",
    "INFERENCE_NUM_THREADS", "AFFINITY", "EXECUTION_DEVICES",
]


def plain(v):
    """Turn OpenVINO property values (ov.Type keys, tuples, enums) into JSON-safe values."""
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [plain(x) for x in v]
    return str(v)


def device_properties(core, dev):
    rec = {"name": dev, "properties": {}, "errors": []}
    try:
        supported = core.get_property(dev, "SUPPORTED_PROPERTIES")
        rec["supported_properties"] = sorted(str(p) for p in supported)
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"SUPPORTED_PROPERTIES: {e}")
        supported = PROPS
    for p in PROPS:
        if p not in [str(s) for s in supported]:
            continue
        try:
            rec["properties"][p] = plain(core.get_property(dev, p))
        except Exception as e:  # noqa: BLE001
            rec["errors"].append(f"{p}: {type(e).__name__}")
    return rec


def _ops():
    try:
        from openvino import opset13 as ops  # 2025+
    except Exception:  # noqa: BLE001
        from openvino.runtime import opset13 as ops  # older
    return ops


def build_matmul_const(ov, ops, np, M, K, N, wtype, group=128, seed=1):
    """x[M,K] f16 @ W[N,K]^T with W stored compressed as a Constant (int8 per-row or int4 group-wise)."""
    rng = np.random.default_rng(seed)
    x = ops.parameter([M, K], ov.Type.f16, name="x")
    if wtype == "int8":
        w = ops.constant(rng.integers(0, 255, size=(N, K), dtype=np.uint8), name="w")
        zp = ops.constant(np.full((N, 1), 128, dtype=np.uint8))
        sc = ops.constant((rng.random((N, 1), dtype=np.float32) * 0.01).astype(np.float16))
        wf = ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc)
        nbytes = N * K + N * 2
    else:  # int4, group-wise symmetric around 8
        g = group
        packed = rng.integers(0, 255, size=(N, K // g, g // 2), dtype=np.uint8)
        w = ov.op.Constant(ov.Tensor(packed, [N, K // g, g], ov.Type.u4), shared_memory=False)
        zp = ov.op.Constant(ov.Tensor(np.full((N, K // g, 1), 0x88, dtype=np.uint8), [N, K // g, 1], ov.Type.u4), shared_memory=False)
        sc = ops.constant((rng.random((N, K // g, 1), dtype=np.float32) * 0.01).astype(np.float16))
        wf = ops.reshape(ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc),
                         ops.constant(np.array([N, K], dtype=np.int64)), special_zero=False)
        nbytes = N * K // 2 + N * (K // g) * 2
    y = ops.matmul(x, wf, transpose_a=False, transpose_b=True)
    return ov.Model([ops.result(y)], [x], f"mm_{wtype}_{M}x{K}x{N}"), nbytes


def build_matmul_param(ov, ops, np, M, K, N, wtype):
    """Same matmul but the quantized weights and scales are *inputs*, so any expert can be bound per call."""
    x = ops.parameter([M, K], ov.Type.f16, name="x")
    if wtype == "int8":
        w = ops.parameter([N, K], ov.Type.u8, name="w")
        sc = ops.parameter([N, 1], ov.Type.f16, name="s")
        zp = ops.constant(np.full((N, 1), 128, dtype=np.uint8))
        wf = ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc)
        params, nbytes = [x, w, sc], N * K + N * 2
    else:
        g = 128
        w = ops.parameter([N, K // g, g], ov.Type.u4, name="w")
        sc = ops.parameter([N, K // g, 1], ov.Type.f16, name="s")
        zp = ov.op.Constant(ov.Tensor(np.full((N, K // g, 1), 0x88, dtype=np.uint8), [N, K // g, 1], ov.Type.u4), shared_memory=False)
        wf = ops.reshape(ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc),
                         ops.constant(np.array([N, K], dtype=np.int64)), special_zero=False)
        params, nbytes = [x, w, sc], N * K // 2 + N * (K // g) * 2
    y = ops.matmul(x, wf, transpose_a=False, transpose_b=True)
    return ov.Model([ops.result(y)], params, f"mmp_{wtype}_{M}x{K}x{N}"), nbytes


def build_chain(ov, ops, np, layers, K, N, wtype="int4", M=1, seed=3):
    """x -> L x (matmul with constant compressed weights -> swish): a drafter-like weight-streaming graph.
    Returns the model and the total compressed weight bytes. N must equal K for chaining."""
    rng = np.random.default_rng(seed)
    x = ops.parameter([M, K], ov.Type.f16, name="x")
    cur = x
    nbytes = 0
    g = 128
    for i in range(layers):
        if wtype == "int8":
            w = ops.constant(rng.integers(0, 255, size=(N, K), dtype=np.uint8))
            zp = ops.constant(np.full((N, 1), 128, dtype=np.uint8))
            sc = ops.constant((rng.random((N, 1), dtype=np.float32) * 0.002).astype(np.float16))
            wf = ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc)
            nbytes += N * K + N * 2
        else:
            packed = rng.integers(0, 255, size=(N, K // g, g // 2), dtype=np.uint8)
            w = ov.op.Constant(ov.Tensor(packed, [N, K // g, g], ov.Type.u4), shared_memory=False)
            zp = ov.op.Constant(ov.Tensor(np.full((N, K // g, 1), 0x88, dtype=np.uint8), [N, K // g, 1], ov.Type.u4), shared_memory=False)
            sc = ops.constant((rng.random((N, K // g, 1), dtype=np.float32) * 0.002).astype(np.float16))
            wf = ops.reshape(ops.multiply(ops.subtract(ops.convert(w, ov.Type.f16), ops.convert(zp, ov.Type.f16)), sc),
                             ops.constant(np.array([N, K], dtype=np.int64)), special_zero=False)
            nbytes += N * K // 2 + N * (K // g) * 2
        cur = ops.relu(ops.matmul(cur, wf, transpose_a=False, transpose_b=True))
    return ov.Model([ops.result(cur)], [x], f"chain{layers}_{wtype}"), nbytes


def bench_chain(ov, ops, np, core, dev, mode, cfg, reps):
    """Weight-streaming rate of a deep constant-weight graph (what a drafter or a vision encoder costs per call)."""
    out = []
    plans = [(16, 2048, "int4"), (16, 2048, "int8")] if mode == "quick" else [(16, 2048, "int4"), (48, 2048, "int4"), (16, 4096, "int4"), (16, 2048, "int8"), (48, 2048, "int8")]
    for layers, K, wtype in plans:
        for M in ([1] if mode == "quick" else [1, 8]):
            rec = {"layers": layers, "K": K, "N": K, "M": M, "wtype": wtype}
            try:
                m, nbytes = build_chain(ov, ops, np, layers, K, K, wtype, M)
                t0 = time.perf_counter()
                cm = core.compile_model(m, dev, cfg)
                rec["compile_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                req = cm.create_infer_request()
                x = (np.random.default_rng(0).random((M, K), dtype=np.float32) - 0.5).astype(np.float16)
                rec["infer"] = time_infer(req, {0: x}, max(10, reps // 3))
                us = rec["infer"]["median_us"]
                rec["weight_bytes"] = nbytes
                rec["eff_weight_gbps"] = round(nbytes / (us * 1e-6) / 1e9, 2)
                rec["gops"] = round(2.0 * M * K * K * layers / (us * 1e-6) / 1e9, 1)
                rec["us_per_layer"] = round(us / layers, 1)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            out.append(rec)
    return out


def bench_host_tensor_weights(ov, ops, np, core, dev, cfg, reps, K, N):
    """Weights-as-Parameter again, but the weight tensor lives in device-context host memory (create_host_tensor):
    the zero-copy path an MoE co-processor would use for RAM-resident experts loaded into L0/USM host memory."""
    rec = {"K": K, "N": N, "M": 1, "wtype": "int8"}
    try:
        ctx = core.get_default_context(dev)
        m, nbytes = build_matmul_param(ov, ops, np, 1, K, N, "int8")
        cm = core.compile_model(m, dev, cfg)
        req = cm.create_infer_request()
        rng = np.random.default_rng(5)
        tw = ctx.create_host_tensor(ov.Type.u8, ov.Shape([N, K]))
        ts = ctx.create_host_tensor(ov.Type.f16, ov.Shape([N, 1]))
        tx = ctx.create_host_tensor(ov.Type.f16, ov.Shape([1, K]))
        tw.data[:] = rng.integers(0, 255, size=(N, K), dtype=np.uint8)
        ts.data[:] = (rng.random((N, 1), dtype=np.float32) * 0.01).astype(np.float16)
        tx.data[:] = (rng.random((1, K), dtype=np.float32) - 0.5).astype(np.float16)
        req.set_tensor("w", tw)
        req.set_tensor("s", ts)
        req.set_tensor("x", tx)
        rec["infer"] = time_infer(req, None, reps) if False else None
        lat = []
        for _ in range(3):
            req.infer()
        for _ in range(reps):
            t = time.perf_counter()
            req.infer()
            lat.append(time.perf_counter() - t)
        lat.sort()
        med = statistics.median(lat)
        rec["infer"] = {"median_us": round(med * 1e6, 1), "min_us": round(lat[0] * 1e6, 1), "reps": reps}
        rec["weight_bytes"] = nbytes
        rec["eff_weight_gbps"] = round(nbytes / med / 1e9, 2)
        # rotate between 4 pre-allocated host tensors (4 different experts) to see the re-binding cost
        tws = [ctx.create_host_tensor(ov.Type.u8, ov.Shape([N, K])) for _ in range(4)]
        for t_ in tws:
            t_.data[:] = rng.integers(0, 255, size=(N, K), dtype=np.uint8)
        lat = []
        for i in range(reps):
            req.set_tensor("w", tws[i % 4])
            t = time.perf_counter()
            req.infer()
            lat.append(time.perf_counter() - t)
        rec["rotating_host_tensors_median_us"] = round(statistics.median(lat) * 1e6, 1)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return rec


def time_infer(req, feed, reps, warm=3):
    for _ in range(warm):
        req.infer(feed)
    lat = []
    for _ in range(reps):
        t = time.perf_counter()
        req.infer(feed)
        lat.append(time.perf_counter() - t)
    lat.sort()
    return {"median_us": round(statistics.median(lat) * 1e6, 1), "min_us": round(lat[0] * 1e6, 1),
            "p90_us": round(lat[int(len(lat) * 0.9)] * 1e6, 1), "reps": reps}


def bench_device(ov, ops, np, core, dev, mode, shapes, cache_dir):
    out = {"device": dev, "matmul_const": [], "matmul_param": [], "errors": []}
    reps = 30 if mode == "quick" else 100
    cfg = {}
    if cache_dir:
        cfg["CACHE_DIR"] = cache_dir
    # 1. launch latency with a tiny graph
    try:
        a = ops.parameter([1, 16], ov.Type.f16, name="a")
        m = ov.Model([ops.result(ops.add(a, ops.constant(np.ones((1, 16), dtype=np.float16))))], [a], "tiny")
        t0 = time.perf_counter()
        cm = core.compile_model(m, dev, cfg)
        out["tiny_compile_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        req = cm.create_infer_request()
        out["tiny_infer"] = time_infer(req, {0: np.ones((1, 16), dtype=np.float16)}, reps)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"tiny: {type(e).__name__}: {str(e)[:300]}")
    # 2. remote / host tensors (zero-copy path)
    try:
        ctx = core.get_default_context(dev)
        rt = {"context_type": type(ctx).__name__, "methods": sorted(m for m in dir(ctx) if "tensor" in m.lower())}
        for meth in ("create_host_tensor", "create_usm_host_tensor"):
            if hasattr(ctx, meth):
                try:
                    t = getattr(ctx, meth)(ov.Type.f16, ov.Shape([1024, 1024]))
                    rt[meth] = {"ok": True, "type": type(t).__name__}
                except Exception as e:  # noqa: BLE001
                    rt[meth] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        out["remote_context"] = rt
    except Exception as e:  # noqa: BLE001
        out["remote_context"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    # 3. deep constant-weight chain (drafter / encoder style) and host-tensor-bound weights
    out["chain"] = bench_chain(ov, ops, np, core, dev, mode, cfg, reps)
    out["host_tensor_weights"] = [bench_host_tensor_weights(ov, ops, np, core, dev, cfg, reps, K, N) for (K, N, _l) in shapes[:2]]
    # 4. matmuls
    for (K, N, label) in shapes:
        for wtype in ("int8", "int4"):
            for M in ([1, 8, 32, 256] if mode == "quick" else [1, 4, 8, 16, 32, 64, 128, 256, 512]):
                rec = {"label": label, "K": K, "N": N, "M": M, "wtype": wtype}
                try:
                    m, nbytes = build_matmul_const(ov, ops, np, M, K, N, wtype)
                    t0 = time.perf_counter()
                    cm = core.compile_model(m, dev, cfg)
                    rec["compile_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                    req = cm.create_infer_request()
                    x = (np.random.default_rng(0).random((M, K), dtype=np.float32) - 0.5).astype(np.float16)
                    rec["infer"] = time_infer(req, {0: x}, reps)
                    us = rec["infer"]["median_us"]
                    rec["weight_bytes"] = nbytes
                    rec["eff_weight_gbps"] = round(nbytes / (us * 1e-6) / 1e9, 2)
                    rec["gops"] = round(2.0 * M * K * N / (us * 1e-6) / 1e9, 1)
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                out["matmul_const"].append(rec)
                if M in (1, 8, 32):
                    rec2 = {"label": label, "K": K, "N": N, "M": M, "wtype": wtype}
                    try:
                        m, nbytes = build_matmul_param(ov, ops, np, M, K, N, wtype)
                        t0 = time.perf_counter()
                        cm = core.compile_model(m, dev, cfg)
                        rec2["compile_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                        req = cm.create_infer_request()
                        rng = np.random.default_rng(1)
                        x = (rng.random((M, K), dtype=np.float32) - 0.5).astype(np.float16)
                        if wtype == "int8":
                            w = rng.integers(0, 255, size=(N, K), dtype=np.uint8)
                            s = (rng.random((N, 1), dtype=np.float32) * 0.01).astype(np.float16)
                            feed = {0: x, 1: w, 2: s}
                        else:
                            packed = rng.integers(0, 255, size=(N, K // 128, 64), dtype=np.uint8)
                            w = ov.Tensor(packed, [N, K // 128, 128], ov.Type.u4)
                            s = (rng.random((N, K // 128, 1), dtype=np.float32) * 0.01).astype(np.float16)
                            feed = {0: x, 1: w, 2: s}
                        rec2["infer"] = time_infer(req, feed, reps)
                        us = rec2["infer"]["median_us"]
                        rec2["weight_bytes"] = nbytes
                        rec2["eff_weight_gbps"] = round(nbytes / (us * 1e-6) / 1e9, 2)
                        # Does binding a different host buffer each call keep the speed? (expert switching)
                        if wtype == "int8":
                            ws = [rng.integers(0, 255, size=(N, K), dtype=np.uint8) for _ in range(4)]
                            lat = []
                            for i in range(reps):
                                t = time.perf_counter()
                                req.infer({0: x, 1: ws[i % 4], 2: s})
                                lat.append(time.perf_counter() - t)
                            rec2["rotating_weights_median_us"] = round(statistics.median(lat) * 1e6, 1)
                            # shared_memory=True wraps the numpy buffer without a copy on the host side
                            try:
                                tw = ov.Tensor(ws[0], shared_memory=True)
                                req.set_tensor("w", tw)
                                req.set_tensor("x", ov.Tensor(x, shared_memory=True))
                                req.set_tensor("s", ov.Tensor(s, shared_memory=True))
                                lat = []
                                for _ in range(reps):
                                    t = time.perf_counter()
                                    req.infer()
                                    lat.append(time.perf_counter() - t)
                                rec2["shared_memory_tensor_median_us"] = round(statistics.median(lat) * 1e6, 1)
                            except Exception as e:  # noqa: BLE001
                                rec2["shared_memory_tensor_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    except Exception as e:  # noqa: BLE001
                        rec2["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    out["matmul_param"].append(rec2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["none", "quick", "full"], default="none")
    ap.add_argument("--devices", default="")
    ap.add_argument("--contention", default="", help="program to run concurrently (e.g. <bench-dir>/ramread 4096)")
    ap.add_argument("--cache-dir", default="", help="OpenVINO compile cache dir")
    ap.add_argument("--all-gpus", action="store_true", help="also probe non-Intel OpenCL GPUs that OpenVINO lists")
    ap.add_argument("--shapes", default=os.environ.get("LLAMA_OPTIMIZER_OV_SHAPES", "s1:1024x1024,s2:2048x2048,s3:4096x4096,s4:4096x16384"),
                    help="label:KxN list (K = input width, N = output width). The installer passes the target models' "
                         "shapes; the default is a synthetic ladder")
    args = ap.parse_args()
    result = {"openvino": None, "devices": [], "bench": [], "errors": []}
    try:
        import numpy as np
        import openvino as ov
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"import: {type(e).__name__}: {e}")
        json.dump(result, sys.stdout, indent=1)
        return
    result["openvino"] = ov.__version__
    core = ov.Core()
    devs = core.available_devices
    result["available_devices"] = devs
    # OpenVINO's GPU plugin also lists non-Intel OpenCL devices (e.g. an NVIDIA card as GPU.1) and fails to compile for
    # them; keep only Intel GPUs unless --all-gpus is given.
    if not args.all_gpus:
        kept = []
        for d in devs:
            if d.startswith("GPU"):
                try:
                    if "Intel" not in str(core.get_property(d, "FULL_DEVICE_NAME")):
                        result.setdefault("skipped_devices", []).append(d)
                        continue
                except Exception:  # noqa: BLE001
                    pass
            kept.append(d)
        devs = kept
    want = [d for d in args.devices.split(",") if d] or devs
    for d in devs:
        if any(d == w or d.startswith(w + ".") for w in want) or d in want:
            result["devices"].append(device_properties(core, d))
    if args.bench != "none":
        ops = _ops()
        shapes = []
        for item in args.shapes.split(","):
            label, dims = item.split(":")
            K, N = (int(v) for v in dims.split("x"))
            shapes.append((K, N, label))
        if args.bench == "quick":
            shapes = shapes[:3]  # the largest shape runs in full mode only
        proc = None
        if args.contention:
            try:
                proc = subprocess.Popen(args.contention.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                result["contention"] = args.contention
            except Exception as e:  # noqa: BLE001
                result["errors"].append(f"contention: {e}")
        try:
            for d in devs:
                if d in want or any(d.startswith(w + ".") for w in want):
                    t0 = time.perf_counter()
                    b = bench_device(ov, ops, np, core, d, args.bench, shapes, args.cache_dir)
                    b["seconds"] = round(time.perf_counter() - t0, 1)
                    result["bench"].append(b)
        finally:
            if proc is not None:
                proc.kill()
    json.dump(plain(result), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
