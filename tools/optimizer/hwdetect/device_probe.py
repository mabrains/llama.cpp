#!/usr/bin/env python3
"""Low-level device probe through vendor runtime libraries, using only ctypes (standard library).

Run as a subprocess by hwdetect.py so that a misbehaving driver cannot take the main script down.
Prints one JSON object. Never needs root. Read-only: it only queries properties and allocates and frees a few
small test buffers (to learn whether zero-copy host memory works on each device).

Probes:
  cuda        NVIDIA driver API (libcuda.so / nvcuda.dll): devices, SM count, compute capability, VRAM, L2, memory
              clock and bus width, PCI bus id, plus a quick check that a context can be created (device access).
  level_zero  Intel Level Zero (libze_loader): drivers, devices (GPU and NPU/VPU), EU/slice counts, clock, memory,
              compute properties, and whether zeMemAllocHost / zeMemAllocShared succeed (zero-copy host memory).
  opencl      Any OpenCL ICD (libOpenCL): platforms, devices, compute units, global memory, host-unified memory and
              SVM capability bits.

Usage: python3 -I device_probe.py [cuda|level_zero|opencl ...]   (default: all)
"""
import ctypes
import ctypes.util
import json
import os
import platform
import sys
import time


def _load(names):
    for n in names:
        try:
            return ctypes.CDLL(n), n
        except OSError:
            continue
    return None, None


# --------------------------------------------------------------------------------------------- CUDA driver API
def probe_cuda():
    out = {"available": False, "library": None, "devices": [], "errors": []}
    names = ["nvcuda.dll"] if platform.system() == "Windows" else ["libcuda.so.1", "libcuda.so"]
    lib, used = _load(names)
    if lib is None:
        out["errors"].append("libcuda not found")
        return out
    out["library"] = used
    try:
        lib.cuInit.restype = ctypes.c_int
        rc = lib.cuInit(0)
        if rc != 0:
            out["errors"].append(f"cuInit failed with CUresult {rc} (100 = no device, 999 = unknown/driver problem)")
            return out
        ver = ctypes.c_int()
        lib.cuDriverGetVersion(ctypes.byref(ver))
        out["driver_api_version"] = f"{ver.value // 1000}.{(ver.value % 1000) // 10}"
        n = ctypes.c_int()
        rc = lib.cuDeviceGetCount(ctypes.byref(n))
        if rc != 0:
            out["errors"].append(f"cuDeviceGetCount failed {rc}")
            return out
        out["available"] = True
        ATTR = {  # CUdevice_attribute values (cuda.h)
            "max_threads_per_block": 1, "warp_size": 10, "multiprocessor_count": 16, "integrated": 18,
            "can_map_host_memory": 19, "compute_mode": 20, "concurrent_kernels": 31, "ecc_enabled": 32,
            "pci_bus_id": 33, "pci_device_id": 34, "memory_clock_khz": 36, "memory_bus_width_bits": 37,
            "l2_cache_bytes": 38, "async_engine_count": 40, "unified_addressing": 41, "pci_domain_id": 50,
            "cc_major": 75, "cc_minor": 76, "managed_memory": 83, "multi_gpu_board": 84,
            "pageable_memory_access": 88, "concurrent_managed_access": 89, "cooperative_launch": 95,
            "max_shared_memory_per_block_optin": 97, "pageable_memory_access_uses_host_page_tables": 100,
            "direct_managed_mem_access_from_host": 101, "virtual_memory_management_supported": 102,
            "handle_type_posix_fd_supported": 103, "generic_compression_supported": 110,
            "gpu_direct_rdma_supported": 116, "memory_pools_supported": 115, "cluster_launch": 120,
            "clock_rate_khz": 13, "max_shared_memory_per_multiprocessor": 81, "max_registers_per_multiprocessor": 82,
            "host_numa_id": 134, "numa_config": 133, "mps_enabled": 132,
        }
        for i in range(n.value):
            dev = ctypes.c_int()
            if lib.cuDeviceGet(ctypes.byref(dev), i) != 0:
                continue
            name = ctypes.create_string_buffer(256)
            lib.cuDeviceGetName(name, 256, dev)
            total = ctypes.c_size_t()
            lib.cuDeviceTotalMem_v2(ctypes.byref(total), dev)
            d = {"index": i, "name": name.value.decode(errors="replace"), "vram_total_bytes": total.value, "attributes": {}}
            for k, a in ATTR.items():
                v = ctypes.c_int()
                if lib.cuDeviceGetAttribute(ctypes.byref(v), a, dev) == 0:
                    d["attributes"][k] = v.value
            at = d["attributes"]
            d["compute_capability"] = f"{at.get('cc_major')}.{at.get('cc_minor')}"
            d["sm_count"] = at.get("multiprocessor_count")
            d["pci_bdf"] = "%04x:%02x:%02x.0" % (at.get("pci_domain_id", 0), at.get("pci_bus_id", 0), at.get("pci_device_id", 0))
            if at.get("memory_clock_khz") and at.get("memory_bus_width_bits"):
                # GDDR effective data rate = 2 x reported clock; peak bytes/s = rate x width / 8
                d["vram_theoretical_gbps"] = round(2 * at["memory_clock_khz"] * 1e3 * at["memory_bus_width_bits"] / 8 / 1e9, 1)
            uuid = (ctypes.c_ubyte * 16)()
            if hasattr(lib, "cuDeviceGetUuid_v2") and lib.cuDeviceGetUuid_v2(uuid, dev) == 0:
                d["uuid"] = bytes(uuid).hex()
            # Device access check: create and destroy a context (needs /dev/nvidia* permissions).
            ctx = ctypes.c_void_p()
            t0 = time.perf_counter()
            rc = lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
            if rc == 0:
                d["context_create_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                free_b, tot_b = ctypes.c_size_t(), ctypes.c_size_t()
                if lib.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b)) == 0:
                    d["vram_free_bytes_with_context"] = free_b.value
                # Launch/sync latency proxy: time an empty-queue cuCtxSynchronize and a tiny D2D copy.
                lat = []
                for _ in range(20):
                    t1 = time.perf_counter()
                    lib.cuCtxSynchronize()
                    lat.append(time.perf_counter() - t1)
                lat.sort()
                d["ctx_synchronize_us_median"] = round(lat[len(lat) // 2] * 1e6, 1)
                a, b = ctypes.c_void_p(), ctypes.c_void_p()
                if lib.cuMemAlloc_v2(ctypes.byref(a), 4096) == 0 and lib.cuMemAlloc_v2(ctypes.byref(b), 4096) == 0:
                    lat = []
                    for _ in range(50):
                        t1 = time.perf_counter()
                        lib.cuMemcpyDtoD_v2(b, a, 4096)
                        lib.cuCtxSynchronize()
                        lat.append(time.perf_counter() - t1)
                    lat.sort()
                    d["tiny_copy_roundtrip_us_median"] = round(lat[len(lat) // 2] * 1e6, 1)
                    lib.cuMemFree_v2(a)
                    lib.cuMemFree_v2(b)
                # Pinned host memory (needed for zero-copy PCIe reads of RAM-resident experts).
                hp = ctypes.c_void_p()
                rc2 = lib.cuMemHostAlloc(ctypes.byref(hp), 1 << 20, 1 | 2)  # PORTABLE | DEVICEMAP
                d["pinned_mapped_host_alloc_ok"] = rc2 == 0
                if rc2 == 0:
                    lib.cuMemFreeHost(hp)
                # Register an existing malloc'd buffer (how a mmap'd GGUF region could be pinned in place).
                buf = ctypes.create_string_buffer(1 << 20)
                rc3 = lib.cuMemHostRegister_v2(ctypes.cast(buf, ctypes.c_void_p), 1 << 20, 1 | 2)
                d["host_register_existing_memory_ok"] = rc3 == 0
                if rc3 == 0:
                    lib.cuMemHostUnregister(ctypes.cast(buf, ctypes.c_void_p))
                lib.cuCtxDestroy_v2(ctx)
                d["access"] = {"ok": True}
            else:
                d["access"] = {"ok": False, "reason": f"cuCtxCreate failed with CUresult {rc} (e.g. 101 invalid device, 304 OS call failed, 999 unknown; check /dev/nvidia* permissions)"}
            out["devices"].append(d)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"{type(e).__name__}: {e}")
    return out


# --------------------------------------------------------------------------------------------- Level Zero
class ZeDeviceProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("type", ctypes.c_int), ("vendorId", ctypes.c_uint32),
        ("deviceId", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("subdeviceId", ctypes.c_uint32),
        ("coreClockRate", ctypes.c_uint32), ("maxMemAllocSize", ctypes.c_uint64), ("maxHardwareContexts", ctypes.c_uint32),
        ("maxCommandQueuePriority", ctypes.c_uint32), ("numThreadsPerEU", ctypes.c_uint32), ("physicalEUSimdWidth", ctypes.c_uint32),
        ("numEUsPerSubslice", ctypes.c_uint32), ("numSubslicesPerSlice", ctypes.c_uint32), ("numSlices", ctypes.c_uint32),
        ("timerResolution", ctypes.c_uint64), ("timestampValidBits", ctypes.c_uint32), ("kernelTimestampValidBits", ctypes.c_uint32),
        ("uuid", ctypes.c_ubyte * 16), ("name", ctypes.c_char * 256),
    ]


class ZeDeviceComputeProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("maxTotalGroupSize", ctypes.c_uint32),
        ("maxGroupSizeX", ctypes.c_uint32), ("maxGroupSizeY", ctypes.c_uint32), ("maxGroupSizeZ", ctypes.c_uint32),
        ("maxGroupCountX", ctypes.c_uint32), ("maxGroupCountY", ctypes.c_uint32), ("maxGroupCountZ", ctypes.c_uint32),
        ("maxSharedLocalMemory", ctypes.c_uint32), ("numSubGroupSizes", ctypes.c_uint32), ("subGroupSizes", ctypes.c_uint32 * 8),
    ]


class ZeDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32), ("maxClockRate", ctypes.c_uint32),
        ("maxBusWidth", ctypes.c_uint32), ("totalSize", ctypes.c_uint64), ("name", ctypes.c_char * 256),
    ]


class ZeDeviceMemoryAccessProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("hostAllocCapabilities", ctypes.c_uint32),
        ("deviceAllocCapabilities", ctypes.c_uint32), ("sharedSingleDeviceAllocCapabilities", ctypes.c_uint32),
        ("sharedCrossDeviceAllocCapabilities", ctypes.c_uint32), ("sharedSystemAllocCapabilities", ctypes.c_uint32),
    ]


class ZeDriverProperties(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("uuid", ctypes.c_ubyte * 16), ("driverVersion", ctypes.c_uint32)]


class ZeIntelDeviceModuleDpExpProperties(ctypes.Structure):
    # ZE_intel_experimental_device_module_dp_properties: flags 1 = DP4A (int8 dot), 2 = DPAS (XMX matrix engines)
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32)]


class ZeDeviceModuleProperties(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("spirvVersionSupported", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("fp16flags", ctypes.c_uint32), ("fp32flags", ctypes.c_uint32), ("fp64flags", ctypes.c_uint32), ("maxArgumentsSize", ctypes.c_uint32),
        ("printfBufferSize", ctypes.c_uint32), ("nativeKernelSupported", ctypes.c_ubyte * 16),
    ]


class ZeDevicePciExtProperties(ctypes.Structure):
    # ZE_extension_pci_properties: address (domain, bus, device, function), maxSpeed (genVersion, width, maxBandwidth)
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("domain", ctypes.c_uint32), ("bus", ctypes.c_uint32),
                ("device", ctypes.c_uint32), ("function", ctypes.c_uint32), ("genVersion", ctypes.c_int32), ("width", ctypes.c_int32),
                ("maxBandwidth", ctypes.c_int64)]


class ZeDeviceExternalMemoryProperties(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("memoryAllocationImportTypes", ctypes.c_uint32),
                ("memoryAllocationExportTypes", ctypes.c_uint32), ("imageImportTypes", ctypes.c_uint32), ("imageExportTypes", ctypes.c_uint32)]


ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES = 0xc
ZE_EXTERNAL_MEMORY_TYPE = {0x1: "opaque_fd", 0x2: "dma_buf", 0x4: "opaque_win32", 0x8: "opaque_win32_kmt", 0x10: "d3d11_texture",
                           0x20: "d3d11_texture_kmt", 0x40: "d3d12_heap", 0x80: "d3d12_resource", 0x100: "standard_allocation (host pointer import)"}
ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES = 0x5
ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES = 0x00010008
# Intel extension (ze_intel_gpu.h, not in the installed Khronos headers): the driver fills the dp4a flag with this value
ZE_STRUCTURE_TYPE_INTEL_DEVICE_MODULE_DP_EXP_PROPERTIES = 0x00030013
ZE_DEVICE_MODULE_FLAG = {1: "fp16", 2: "fp64", 4: "int64_atomics", 8: "dp4a"}
ZE_INTEL_DP_FLAG = {1: "dp4a", 2: "dpas_xmx"}


class ZeContextDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32)]


class ZeHostMemAllocDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32)]


class ZeDeviceMemAllocDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32), ("ordinal", ctypes.c_uint32)]


class ZeDriverExtensionProperties(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 256), ("version", ctypes.c_uint32)]


ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES = 0x1
ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x3
ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES = 0x4
ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES = 0x7
ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES = 0x8
ZE_STRUCTURE_TYPE_CONTEXT_DESC = 0xd
ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x15
ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x16
ZE_DEVICE_TYPE = {1: "GPU", 2: "CPU", 3: "FPGA", 4: "MCA", 5: "VPU/NPU"}
ZE_MEM_ACCESS_CAP = {1: "rw", 2: "atomic", 4: "concurrent", 8: "concurrent_atomic"}


def _caps(bits):
    return [n for b, n in ZE_MEM_ACCESS_CAP.items() if bits & b]


def probe_level_zero():
    out = {"available": False, "library": None, "drivers": [], "errors": []}
    names = ["ze_loader.dll"] if platform.system() == "Windows" else ["libze_loader.so.1", "libze_loader.so"]
    lib, used = _load(names)
    if lib is None:
        out["errors"].append("libze_loader not found")
        return out
    out["library"] = used
    os.environ.setdefault("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "1")
    try:
        rc = lib.zeInit(0)
        if rc != 0:
            out["errors"].append(f"zeInit failed 0x{rc & 0xffffffff:x} (0x78000001 = uninitialized / no driver; 0x78000003 = device lost)")
            return out
        n = ctypes.c_uint32(0)
        lib.zeDriverGet(ctypes.byref(n), None)
        drivers = (ctypes.c_void_p * max(1, n.value))()
        lib.zeDriverGet(ctypes.byref(n), drivers)
        out["available"] = n.value > 0
        for di in range(n.value):
            drv = drivers[di]
            dp = ZeDriverProperties(stype=ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES)
            lib.zeDriverGetProperties(drv, ctypes.byref(dp))
            v = dp.driverVersion
            drec = {"index": di, "driver_version": f"{v >> 24}.{(v >> 16) & 0xff}.{v & 0xffff}", "devices": [], "extensions": []}
            api = ctypes.c_int()
            if lib.zeDriverGetApiVersion(drv, ctypes.byref(api)) == 0:
                drec["api_version"] = f"{api.value >> 16}.{api.value & 0xffff}"
            ne = ctypes.c_uint32(0)
            if lib.zeDriverGetExtensionProperties(drv, ctypes.byref(ne), None) == 0 and ne.value:
                exts = (ZeDriverExtensionProperties * ne.value)()
                lib.zeDriverGetExtensionProperties(drv, ctypes.byref(ne), exts)
                drec["extensions"] = sorted(e.name.decode(errors="replace") for e in exts)
            # Experimental host-pointer import (zero-copy of existing malloc/mmap memory).
            fn = ctypes.c_void_p()
            rc = lib.zeDriverGetExtensionFunctionAddress(drv, b"zexDriverImportExternalPointer", ctypes.byref(fn))
            drec["import_external_host_pointer_fn"] = bool(rc == 0 and fn.value)
            nd = ctypes.c_uint32(0)
            lib.zeDeviceGet(drv, ctypes.byref(nd), None)
            devs = (ctypes.c_void_p * max(1, nd.value))()
            lib.zeDeviceGet(drv, ctypes.byref(nd), devs)
            for i in range(nd.value):
                dev = devs[i]
                p = ZeDeviceProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES)
                lib.zeDeviceGetProperties(dev, ctypes.byref(p))
                d = {
                    "index": i, "name": p.name.decode(errors="replace"), "type": ZE_DEVICE_TYPE.get(p.type, str(p.type)),
                    "vendor_id": f"{p.vendorId:04x}", "device_id": f"{p.deviceId:04x}", "flags": p.flags,
                    "integrated": bool(p.flags & 1), "core_clock_mhz": p.coreClockRate, "max_mem_alloc_bytes": p.maxMemAllocSize,
                    "eu": {"threads_per_eu": p.numThreadsPerEU, "simd_width": p.physicalEUSimdWidth, "eus_per_subslice": p.numEUsPerSubslice,
                           "subslices_per_slice": p.numSubslicesPerSlice, "slices": p.numSlices,
                           "total_eus": p.numEUsPerSubslice * p.numSubslicesPerSlice * p.numSlices},
                    "uuid": bytes(p.uuid).hex(),
                }
                cp = ZeDeviceComputeProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES)
                if lib.zeDeviceGetComputeProperties(dev, ctypes.byref(cp)) == 0:
                    d["compute"] = {"max_group_size": cp.maxTotalGroupSize, "shared_local_memory_bytes": cp.maxSharedLocalMemory,
                                    "subgroup_sizes": list(cp.subGroupSizes)[: cp.numSubGroupSizes]}
                nm = ctypes.c_uint32(0)
                lib.zeDeviceGetMemoryProperties(dev, ctypes.byref(nm), None)
                if nm.value:
                    mem = (ZeDeviceMemoryProperties * nm.value)()
                    for m in mem:
                        m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES
                    lib.zeDeviceGetMemoryProperties(dev, ctypes.byref(nm), mem)
                    d["memories"] = [{"name": m.name.decode(errors="replace"), "total_bytes": m.totalSize, "max_clock_mhz": m.maxClockRate,
                                      "bus_width_bits": m.maxBusWidth} for m in mem]
                dp = ZeIntelDeviceModuleDpExpProperties(stype=ZE_STRUCTURE_TYPE_INTEL_DEVICE_MODULE_DP_EXP_PROPERTIES)
                mp = ZeDeviceModuleProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES, pNext=ctypes.cast(ctypes.pointer(dp), ctypes.c_void_p))
                if lib.zeDeviceGetModuleProperties(dev, ctypes.byref(mp)) == 0:
                    d["module"] = {"flags": [n for b, n in ZE_DEVICE_MODULE_FLAG.items() if mp.flags & b],
                                   "spirv_version": f"{mp.spirvVersionSupported >> 16}.{(mp.spirvVersionSupported >> 8) & 0xff}",
                                   "intel_dp": [n for b, n in ZE_INTEL_DP_FLAG.items() if dp.flags & b]}
                em = ZeDeviceExternalMemoryProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES)
                if lib.zeDeviceGetExternalMemoryProperties(dev, ctypes.byref(em)) == 0:
                    d["external_memory"] = {"import": [n for b, n in ZE_EXTERNAL_MEMORY_TYPE.items() if em.memoryAllocationImportTypes & b],
                                            "export": [n for b, n in ZE_EXTERNAL_MEMORY_TYPE.items() if em.memoryAllocationExportTypes & b]}
                pci = ZeDevicePciExtProperties(stype=ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES)
                if hasattr(lib, "zeDevicePciGetPropertiesExt") and lib.zeDevicePciGetPropertiesExt(dev, ctypes.byref(pci)) == 0:
                    d["pci"] = {"bdf": "%04x:%02x:%02x.%d" % (pci.domain, pci.bus, pci.device, pci.function), "gen": pci.genVersion,
                                "width": pci.width, "max_bandwidth_bytes_s": pci.maxBandwidth}
                ma = ZeDeviceMemoryAccessProperties(stype=ZE_STRUCTURE_TYPE_DEVICE_MEMORY_ACCESS_PROPERTIES)
                if lib.zeDeviceGetMemoryAccessProperties(dev, ctypes.byref(ma)) == 0:
                    d["memory_access"] = {"host_alloc": _caps(ma.hostAllocCapabilities), "device_alloc": _caps(ma.deviceAllocCapabilities),
                                          "shared_single_device": _caps(ma.sharedSingleDeviceAllocCapabilities),
                                          "shared_cross_device": _caps(ma.sharedCrossDeviceAllocCapabilities),
                                          "shared_system": _caps(ma.sharedSystemAllocCapabilities)}
                # Zero-copy checks: can we allocate host (USM host) and shared memory for this device?
                ctx = ctypes.c_void_p()
                cdesc = ZeContextDesc(stype=ZE_STRUCTURE_TYPE_CONTEXT_DESC)
                t0 = time.perf_counter()
                rc = lib.zeContextCreate(drv, ctypes.byref(cdesc), ctypes.byref(ctx))
                if rc == 0:
                    d["context_create_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
                    hdesc = ZeHostMemAllocDesc(stype=ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC)
                    ddesc = ZeDeviceMemAllocDesc(stype=ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC)
                    ptr = ctypes.c_void_p()
                    rc1 = lib.zeMemAllocHost(ctx, ctypes.byref(hdesc), ctypes.c_size_t(64 << 20), ctypes.c_size_t(4096), ctypes.byref(ptr))
                    d["usm_host_alloc_64mib"] = {"ok": rc1 == 0, "rc": f"0x{rc1 & 0xffffffff:x}"}
                    if rc1 == 0:
                        lib.zeMemFree(ctx, ptr)
                    ptr = ctypes.c_void_p()
                    rc2 = lib.zeMemAllocShared(ctx, ctypes.byref(ddesc), ctypes.byref(hdesc), ctypes.c_size_t(64 << 20), ctypes.c_size_t(4096), dev, ctypes.byref(ptr))
                    d["usm_shared_alloc_64mib"] = {"ok": rc2 == 0, "rc": f"0x{rc2 & 0xffffffff:x}"}
                    if rc2 == 0:
                        lib.zeMemFree(ctx, ptr)
                    ptr = ctypes.c_void_p()
                    rc3 = lib.zeMemAllocDevice(ctx, ctypes.byref(ddesc), ctypes.c_size_t(64 << 20), ctypes.c_size_t(4096), dev, ctypes.byref(ptr))
                    d["device_alloc_64mib"] = {"ok": rc3 == 0, "rc": f"0x{rc3 & 0xffffffff:x}"}
                    if rc3 == 0:
                        lib.zeMemFree(ctx, ptr)
                    if drec["import_external_host_pointer_fn"]:
                        # zexDriverImportExternalPointer(ze_driver_handle_t, void* ptr, size_t size)
                        f = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(fn.value)
                        buf = ctypes.create_string_buffer(1 << 20)
                        rc4 = f(drv, ctypes.cast(buf, ctypes.c_void_p), 1 << 20)
                        d["import_external_host_pointer_1mib"] = {"ok": rc4 == 0, "rc": f"0x{rc4 & 0xffffffff:x}"}
                        if rc4 == 0:
                            fn2 = ctypes.c_void_p()
                            if lib.zeDriverGetExtensionFunctionAddress(drv, b"zexDriverReleaseImportedPointer", ctypes.byref(fn2)) == 0 and fn2.value:
                                ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(fn2.value)(drv, ctypes.cast(buf, ctypes.c_void_p))
                    lib.zeContextDestroy(ctx)
                    d["access"] = {"ok": True}
                else:
                    d["access"] = {"ok": False, "reason": f"zeContextCreate failed 0x{rc & 0xffffffff:x}"}
                drec["devices"].append(d)
            out["drivers"].append(drec)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"{type(e).__name__}: {e}")
    return out


# --------------------------------------------------------------------------------------------- OpenCL
CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
CL_INFO = {  # cl_device_info values (CL/cl.h)
    "type": (0x1000, "u64"), "max_compute_units": (0x1002, "u32"), "max_clock_mhz": (0x100C, "u32"),
    "global_mem_bytes": (0x101F, "u64"), "max_mem_alloc_bytes": (0x1010, "u64"), "local_mem_bytes": (0x1023, "u64"),
    "host_unified_memory": (0x1035, "u32"), "name": (0x102B, "str"), "vendor": (0x102C, "str"),
    "driver_version": (0x102D, "str"), "version": (0x102F, "str"), "extensions": (0x1030, "str"),
    "svm_capabilities": (0x1053, "u64"), "mem_base_addr_align_bits": (0x1019, "u32"), "preferred_vector_width_half": (0x1034, "u32"),
}
CL_DEVICE_TYPE = {2: "CPU", 4: "GPU", 8: "ACCELERATOR", 16: "CUSTOM"}
CL_SVM = {1: "coarse_grain_buffer", 2: "fine_grain_buffer", 4: "fine_grain_system", 8: "atomics"}


def probe_opencl():
    out = {"available": False, "library": None, "platforms": [], "errors": []}
    names = ["OpenCL.dll"] if platform.system() == "Windows" else ["libOpenCL.so.1", "libOpenCL.so"]
    if platform.system() == "Darwin":
        names = ["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
    lib, used = _load(names)
    if lib is None:
        out["errors"].append("libOpenCL not found")
        return out
    out["library"] = used
    try:
        n = ctypes.c_uint32(0)
        rc = lib.clGetPlatformIDs(0, None, ctypes.byref(n))
        if rc != 0 or n.value == 0:
            out["errors"].append(f"clGetPlatformIDs rc={rc} count={n.value}")
            return out
        out["available"] = True
        plats = (ctypes.c_void_p * n.value)()
        lib.clGetPlatformIDs(n.value, plats, None)
        for p in plats:
            prec = {"devices": []}
            for key, pid in (("name", 0x0902), ("vendor", 0x0903), ("version", 0x0901)):
                buf = ctypes.create_string_buffer(1024)
                lib.clGetPlatformInfo(ctypes.c_void_p(p), pid, 1024, buf, None)
                prec[key] = buf.value.decode(errors="replace")
            nd = ctypes.c_uint32(0)
            if lib.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_uint64(CL_DEVICE_TYPE_ALL), 0, None, ctypes.byref(nd)) != 0 or nd.value == 0:
                out["platforms"].append(prec)
                continue
            devs = (ctypes.c_void_p * nd.value)()
            lib.clGetDeviceIDs(ctypes.c_void_p(p), ctypes.c_uint64(CL_DEVICE_TYPE_ALL), nd.value, devs, None)
            for dv in devs:
                d = {}
                for key, (code, kind) in CL_INFO.items():
                    if kind == "str":
                        buf = ctypes.create_string_buffer(16384)
                        if lib.clGetDeviceInfo(ctypes.c_void_p(dv), code, 16384, buf, None) == 0:
                            d[key] = buf.value.decode(errors="replace")
                    else:
                        v = ctypes.c_uint64() if kind == "u64" else ctypes.c_uint32()
                        if lib.clGetDeviceInfo(ctypes.c_void_p(dv), code, ctypes.sizeof(v), ctypes.byref(v), None) == 0:
                            d[key] = v.value
                d["type"] = CL_DEVICE_TYPE.get(d.get("type"), str(d.get("type")))
                d["host_unified_memory"] = bool(d.get("host_unified_memory"))
                d["svm"] = [nm for b, nm in CL_SVM.items() if d.get("svm_capabilities", 0) & b]
                exts = d.pop("extensions", "")
                d["extensions_of_interest"] = sorted(e for e in exts.split() if any(
                    k in e for k in ("usm", "unified_shared", "subgroups", "dot", "integer", "fp16", "bf16", "matrix", "mem_import", "external_memory", "device_attribute")))
                prec["devices"].append(d)
            out["platforms"].append(prec)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"{type(e).__name__}: {e}")
    return out


PROBES = {"cuda": probe_cuda, "level_zero": probe_level_zero, "opencl": probe_opencl}

if __name__ == "__main__":
    which = sys.argv[1:] or list(PROBES)
    result = {}
    for w in which:
        if w in PROBES:
            result[w] = PROBES[w]()
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
