#!/usr/bin/env python3
"""hwdetect: read-only hardware and SDK detection for the llama.cpp build-and-run planner.

Writes one JSON machine profile. Python 3.8+, standard library only; the optional probes are subprocesses
(device_probe.py through ctypes, ov_probe.py through an OpenVINO-equipped interpreter) so a bad driver cannot kill
the main script. Never needs root; never changes the system. Works, or degrades gracefully, on Linux, Windows and
macOS (Linux is the most complete path; the others report what their command-line tools expose).

  python3 -I tools/optimizer/hwdetect/hwdetect.py --out W/profile.json                    # detection only, a few seconds
  python3 -I tools/optimizer/hwdetect/hwdetect.py --out W/profile.json --measure quick    # + micro-benchmarks (~1-3 min)
  python3 -I tools/optimizer/hwdetect/hwdetect.py --out W/profile.json --measure full     # longer runs (~10-20 min)
  python3 -I tools/optimizer/hwdetect/hwdetect.py --out W/profile.json --measure quick --cache W/profile.json
          # reuse the measurements stored in a previous profile when the hardware fingerprint is unchanged

Measurement tools (built from tools/optimizer/bench/*.c|cu into --bench-dir with --build-bench):
  ramread  (gcc -O3 -fopenmp)        RAM read bandwidth vs thread count
  cpu_dot  (gcc -O3 -march=native)   int8 dot GOPS per CPU set (P-cores, E-cores, all; L2-resident and RAM-streamed)
  membw    (nvcc -O3 -arch=sm_XX)    VRAM read, D2D copy, PCIe H2D/D2H pinned and pageable, free VRAM after context
  ssdread  (gcc -O2 -pthread)        cold sequential / random reads of a large file (needs --ssd-file)
  paths    (nvcc -O3 -arch=sm_XX)    SSD->RAM and SSD->VRAM with O_DIRECT, expert-sized RAM->VRAM copies, RAM->VRAM
                                     while the CPU streams RAM (needs --ssd-file and an NVIDIA GPU)
  ov_probe.py (OpenVINO python)      NPU / iGPU properties, matmul latency at expert shapes, launch latency, host tensors

Every figure in the profile is tagged with how it was obtained: "measured" (run here), "reported" (driver / sysfs /
vendor tool), or "theoretical" (derived from reported clocks and widths). The planner must only trust "measured" for
its cost model and treat the rest as sanity checks.

Nothing in this script contains numbers from a particular machine.
"""
import argparse
import ctypes
import glob
import grp
import hashlib
import json
import mmap
import os
import platform
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

SCHEMA = "hwdetect/1"
HERE = os.path.dirname(os.path.abspath(__file__))
IS_LINUX = platform.system() == "Linux"
IS_WIN = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"

PCI_CLASS = {"0300": "vga", "0302": "3d", "0380": "display_other", "1200": "processing_accelerator", "0b40": "coprocessor",
             "1180": "signal_processing", "0108": "nvme", "0106": "sata", "0200": "ethernet", "0280": "wireless"}
PCI_VENDOR = {"10de": "NVIDIA", "1002": "AMD", "1022": "AMD", "8086": "Intel", "10ee": "Xilinx/AMD", "1172": "Altera/Intel",
              "1ed5": "Moore Threads", "1e06": "Tenstorrent", "17cb": "Qualcomm", "106b": "Apple", "1af4": "virtio", "15ad": "VMware",
              "1a03": "ASPEED", "1234": "QEMU"}
X86_FEATURES = ["sse4_2", "avx", "avx2", "fma", "f16c", "bmi2", "avx_vnni", "avx_vnni_int8", "avx_ne_convert", "avx512f", "avx512bw",
                "avx512vl", "avx512dq", "avx512_vnni", "avx512_bf16", "avx512_fp16", "avx512_vbmi", "amx_tile", "amx_int8", "amx_bf16",
                "amx_fp16", "sha_ni", "aes", "movdir64b", "hybrid_cpu", "ht"]
ARM_FEATURES = ["asimd", "asimdhp", "asimddp", "fphp", "bf16", "i8mm", "sve", "sve2", "svebf16", "svei8mm", "sme", "sme2", "smef16f16"]


# ------------------------------------------------------------------------------------------------ helpers
def run(cmd, timeout=30, env=None):
    """Run a command, return (rc, stdout) or (None, '') if it is missing or fails to start."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return None, ""


def read(path, default=None, strip=True):
    try:
        with open(path, "r", errors="replace") as f:
            s = f.read()
        return s.strip() if strip else s
    except OSError:
        return default


def read_int(path, default=None, base=10):
    s = read(path)
    if s is None or s == "":
        return default
    try:
        return int(s, base) if base != 10 or not s.lower().startswith("0x") else int(s, 16)
    except ValueError:
        return default


def cpulist(s):
    """'0-3,8,10-11' -> [0,1,2,3,8,10,11]"""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def size_to_bytes(s):
    """'36 MiB' / '36M' / '36864K' / '3072K' -> bytes"""
    if s is None:
        return None
    m = re.match(r"\s*([\d.]+)\s*([KMGT]?)i?B?\s*$", str(s), re.I)
    if not m:
        return None
    mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[m.group(2).upper()]
    return int(float(m.group(1)) * mult)


def which_version(exe, args=("--version",), pattern=r"(\d+\.\d+(?:\.\d+)?)"):
    path = shutil.which(exe)
    if not path:
        return None
    rc, out = run([path, *args])
    m = re.search(pattern, out or "")
    return {"path": path, "version": m.group(1) if m else (out or "").strip().splitlines()[0][:80] if out else None}


# ------------------------------------------------------------------------------------------------ OS and user
def probe_os():
    rec = {"system": platform.system(), "release": platform.release(), "version": platform.version(), "machine": platform.machine(),
           "hostname": socket.gethostname(), "python": platform.python_version()}
    if IS_LINUX:
        osr = read("/etc/os-release", "") or ""
        for line in osr.splitlines():
            if line.startswith("PRETTY_NAME="):
                rec["distro"] = line.split("=", 1)[1].strip('"')
        rec["kernel_cmdline_iommu"] = "iommu" in (read("/proc/cmdline", "") or "")
        rec["container"] = os.path.exists("/.dockerenv") or "docker" in (read("/proc/1/cgroup", "") or "")
        rec["wsl"] = "microsoft" in platform.release().lower()
        rec["dmi"] = {k: read(f"/sys/class/dmi/id/{k}") for k in ("sys_vendor", "product_name", "product_family", "board_name", "bios_version", "bios_date")}
    elif IS_MAC:
        rc, out = run(["sw_vers"])
        rec["sw_vers"] = out.strip()
        rc, out = run(["sysctl", "-n", "hw.model"])
        rec["model"] = out.strip()
    elif IS_WIN:
        rec["edition"] = platform.win32_edition() if hasattr(platform, "win32_edition") else None
    return rec


def try_open(path, flags=os.O_RDWR):
    try:
        fd = os.open(path, flags | getattr(os, "O_CLOEXEC", 0))
        os.close(fd)
        return {"ok": True}
    except OSError as e:
        reason = e.strerror
        try:
            st = os.stat(path)
            g = grp.getgrgid(st.st_gid).gr_name
            mode = stat.filemode(st.st_mode)
            if e.errno in (13, 1):
                me = pwd.getpwuid(os.getuid()).pw_name
                in_group = st.st_gid in os.getgroups()
                reason = (f"{e.strerror}: node is {mode} owner {pwd.getpwuid(st.st_uid).pw_name} group {g}; user {me} "
                          f"{'is' if in_group else 'is NOT'} in group {g} in this session"
                          + ("" if in_group else f" (add the user to '{g}' and log in again, or run under `sg {g} -c ...`)"))
        except (OSError, KeyError):
            pass
        return {"ok": False, "errno": e.errno, "reason": reason}


def probe_access():
    rec = {}
    if IS_WIN:
        rec["user"] = os.environ.get("USERNAME")
        rec["note"] = "Windows: device access is per-driver; no device nodes to test"
        return rec
    rec["user"] = pwd.getpwuid(os.getuid()).pw_name
    rec["groups"] = sorted(grp.getgrgid(g).gr_name for g in os.getgroups() if _grp_ok(g))
    nodes = {}
    for pat in ("/dev/dri/renderD*", "/dev/dri/card*", "/dev/accel/accel*", "/dev/nvidia[0-9]*", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/kfd",
                "/dev/fastrpc-*", "/dev/ion", "/dev/xclmgmt*", "/dev/dri/by-path/*"):
        for p in sorted(glob.glob(pat)):
            if os.path.islink(p) and "by-path" in p:
                continue
            try:
                st = os.stat(p)
                nodes[p] = {"mode": stat.filemode(st.st_mode), "owner": pwd.getpwuid(st.st_uid).pw_name, "group": grp.getgrgid(st.st_gid).gr_name,
                            "open_rw": try_open(p)}
            except (OSError, KeyError):
                continue
    rec["device_nodes"] = nodes
    return rec


def _grp_ok(g):
    try:
        grp.getgrgid(g)
        return True
    except KeyError:
        return False


# ------------------------------------------------------------------------------------------------ CPU
def probe_cpu():
    rec = {"arch": platform.machine(), "logical_cpus": os.cpu_count(), "features": {}, "flags": [], "errors": []}
    if IS_LINUX:
        info = read("/proc/cpuinfo", "") or ""
        model = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
        rec["model"] = model.group(1).strip() if model else None
        vendor = re.search(r"^vendor_id\s*:\s*(.+)$", info, re.M)
        rec["vendor"] = vendor.group(1).strip() if vendor else None
        flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", info, re.M)
        rec["flags"] = sorted(set(flags.group(1).split())) if flags else []
        fam = re.search(r"^cpu family\s*:\s*(\d+)", info, re.M)
        mdl = re.search(r"^model\s*:\s*(\d+)", info, re.M)
        step = re.search(r"^stepping\s*:\s*(\d+)", info, re.M)
        if fam:
            rec["family_model_stepping"] = [int(fam.group(1)), int(mdl.group(1)) if mdl else None, int(step.group(1)) if step else None]
        # topology
        cores, pkgs, clusters = {}, set(), set()
        cpus = cpulist(read("/sys/devices/system/cpu/online", "0"))
        for c in cpus:
            base = f"/sys/devices/system/cpu/cpu{c}/topology"
            core, pkg = read_int(f"{base}/core_id"), read_int(f"{base}/physical_package_id")
            cl = read_int(f"{base}/cluster_id")
            cores.setdefault((pkg, core), []).append(c)
            pkgs.add(pkg)
            clusters.add(cl)
        rec["sockets"] = len(pkgs)
        rec["physical_cores"] = len(cores)
        rec["smt_active"] = read("/sys/devices/system/cpu/smt/active") == "1"
        rec["threads_per_core_max"] = max(len(v) for v in cores.values()) if cores else 1
        # Intel hybrid: cpu_core / cpu_atom; also derive from max frequency when the sysfs dirs are absent (AMD Zen 5c, ARM big.LITTLE)
        pc, ec, lp = read("/sys/devices/cpu_core/cpus"), read("/sys/devices/cpu_atom/cpus"), read("/sys/devices/cpu_lowpower/cpus")
        hybrid = {"source": None, "p_cores": [], "e_cores": [], "lp_e_cores": []}
        if pc or ec:
            hybrid.update(source="sysfs cpu_core/cpu_atom", p_cores=cpulist(pc), e_cores=cpulist(ec), lp_e_cores=cpulist(lp))
        freqs = {}
        for c in cpus:
            f = read_int(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")
            if f:
                freqs[c] = f // 1000
        if freqs and not hybrid["source"]:
            mx = max(freqs.values())
            fast = [c for c, f in freqs.items() if f >= 0.9 * mx]
            slow = [c for c, f in freqs.items() if f < 0.9 * mx]
            if slow:
                hybrid.update(source="cpufreq max frequency split (heuristic)", p_cores=fast, e_cores=slow)
        if not hybrid["source"]:
            hybrid.update(source="homogeneous", p_cores=cpus)
        rec["hybrid"] = hybrid
        rec["max_mhz_per_cpu"] = freqs
        rec["min_mhz"] = (read_int("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq") or 0) // 1000 or None
        rec["governor"] = read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        rec["energy_perf_pref"] = read("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
        # caches (per cpu0 and one E-core if present)

        def caches(c):
            out = []
            for idx in sorted(glob.glob(f"/sys/devices/system/cpu/cpu{c}/cache/index*")):
                out.append({"level": read_int(f"{idx}/level"), "type": read(f"{idx}/type"), "size_bytes": size_to_bytes(read(f"{idx}/size")),
                            "shared_with_cpus": read(f"{idx}/shared_cpu_list")})
            return out
        rec["caches_cpu0"] = caches(cpus[0]) if cpus else []
        if hybrid["e_cores"]:
            rec["caches_first_e_core"] = caches(hybrid["e_cores"][0])
        # NUMA
        nodes = []
        for n in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
            mem = read(f"{n}/meminfo", "") or ""
            tot = re.search(r"MemTotal:\s+(\d+) kB", mem)
            nodes.append({"node": int(n.rsplit("node", 1)[1]), "cpus": read(f"{n}/cpulist"), "mem_total_bytes": int(tot.group(1)) * 1024 if tot else None})
        rec["numa_nodes"] = nodes
        # lscpu as a cross-check (JSON if available)
        rc, out = run(["lscpu", "-J"])
        if rc == 0:
            try:
                j = json.loads(out)
                rec["lscpu"] = {e["field"].rstrip(":"): e["data"] for e in j.get("lscpu", []) if e.get("field") not in ("Flags:",)}
            except (ValueError, KeyError):
                pass
    elif IS_MAC:
        def sysctl(k):
            rc, out = run(["sysctl", "-n", k])
            return out.strip() if rc == 0 else None
        rec["model"] = sysctl("machdep.cpu.brand_string")
        rec["physical_cores"] = int(sysctl("hw.physicalcpu") or 0)
        rec["sockets"] = 1
        nperf = sysctl("hw.nperflevels")
        hybrid = {"source": "sysctl hw.perflevel*", "p_cores": [], "e_cores": []}
        if nperf and int(nperf) > 1:
            hybrid["p_core_count"] = int(sysctl("hw.perflevel0.physicalcpu") or 0)
            hybrid["e_core_count"] = int(sysctl("hw.perflevel1.physicalcpu") or 0)
            hybrid["p_core_l2_bytes"] = int(sysctl("hw.perflevel0.l2cachesize") or 0)
        rec["hybrid"] = hybrid
        rc, out = run(["sysctl", "hw.optional"])
        rec["flags"] = sorted(line.split(":")[0].replace("hw.optional.", "") for line in out.splitlines() if line.strip().endswith(" 1"))
        rec["caches_cpu0"] = [{"level": 1, "type": "Data", "size_bytes": int(sysctl("hw.l1dcachesize") or 0)},
                              {"level": 2, "type": "Unified", "size_bytes": int(sysctl("hw.l2cachesize") or 0)}]
        rec["memory_bandwidth_note"] = "Apple unified memory: see memory.measured"
    elif IS_WIN:
        rc, out = run(["powershell", "-NoProfile", "-Command",
                       "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize | ConvertTo-Json"], timeout=60)
        try:
            j = json.loads(out)
            j = j[0] if isinstance(j, list) else j
            rec.update(model=j.get("Name"), vendor=j.get("Manufacturer"), physical_cores=j.get("NumberOfCores"), max_mhz=j.get("MaxClockSpeed"),
                       l2_kb_total=j.get("L2CacheSize"), l3_kb=j.get("L3CacheSize"))
        except (ValueError, AttributeError, TypeError):
            rec["errors"].append("Win32_Processor query failed")
        # ISA via IsProcessorFeaturePresent (coarse) and the CPUID instruction is not reachable from Python; mark as partial
        k32 = ctypes.windll.kernel32
        feats = {"sse4_2": 38, "avx": 39, "avx2": 40, "avx512f": 41, "arm_v8_crypto": 30, "arm_v82_dp": 43, "arm_sve": 46, "arm_sve2": 47}
        rec["flags"] = sorted(n for n, code in feats.items() if k32.IsProcessorFeaturePresent(code))
        rec["flags_note"] = "Windows: coarse flags from IsProcessorFeaturePresent; VNNI/AMX need a CPUID helper (planner should run a tiny C probe)"
        rec["hybrid"] = {"source": "unknown on Windows without a native helper", "p_cores": [], "e_cores": []}
    feats = X86_FEATURES if platform.machine().lower() in ("x86_64", "amd64", "i386", "i686") else ARM_FEATURES
    fl = set(rec["flags"])
    rec["features"] = {f: (f in fl) for f in feats}
    if IS_MAC and platform.machine() == "arm64":
        rec["features"]["neon"] = True
        rec["features"]["sme"] = any("SME" in f for f in fl)
    return rec


# ------------------------------------------------------------------------------------------------ memory
def probe_memory():
    rec = {"errors": []}
    if IS_LINUX:
        mi = {}
        for line in (read("/proc/meminfo", "") or "").splitlines():
            k, _, v = line.partition(":")
            mi[k.strip()] = int(v.strip().split()[0]) * 1024 if v.strip() else None
        rec.update(total_bytes=mi.get("MemTotal"), available_bytes=mi.get("MemAvailable"), free_bytes=mi.get("MemFree"),
                   swap_total_bytes=mi.get("SwapTotal"), swap_free_bytes=mi.get("SwapFree"), hugepages_total=(mi.get("HugePages_Total") or 0) // 1024,
                   hugepage_size_bytes=mi.get("Hugepagesize"), cached_bytes=mi.get("Cached"), shmem_bytes=mi.get("Shmem"))
        rec["transparent_hugepage"] = read("/sys/kernel/mm/transparent_hugepage/enabled")
        rec["thp_defrag"] = read("/sys/kernel/mm/transparent_hugepage/defrag")
        rec["overcommit_memory"] = read_int("/proc/sys/vm/overcommit_memory")
        rec["max_map_count"] = read_int("/proc/sys/vm/max_map_count")
        try:
            import resource
            rec["rlimit_memlock_bytes"] = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        except Exception:  # noqa: BLE001
            pass
        # DIMM info is root-only (dmidecode); report the sysfs edac/memory type if visible
        rec["dimm_info"] = "needs root (dmidecode); not read"
        # memory limits of this process's cgroup v2 and its ancestors: they cap the RAM a model server started from
        # here can keep resident, page cache of mmapped weights included
        cg = (read("/proc/self/cgroup", "") or "").splitlines()
        path = next((ln.split("::", 1)[1] for ln in cg if ln.startswith("0::")), None)
        limits = []
        while path is not None:
            d = "/sys/fs/cgroup" + (path if path != "/" else "")
            lim = {k: read(f"{d}/memory.{k}") for k in ("max", "high", "current", "swap.max")}
            lim = {k.replace(".", "_"): int(v) for k, v in lim.items() if v and v != "max" and v.isdigit()}
            if "max" in lim or "high" in lim:
                limits.append(dict(cgroup=path or "/", **{k + "_bytes": v for k, v in lim.items()}))
            path = None if path in ("", "/") else os.path.dirname(path)
        rec["cgroup_memory_limits"] = limits
    elif IS_MAC:
        rc, out = run(["sysctl", "-n", "hw.memsize"])
        rec["total_bytes"] = int(out) if rc == 0 else None
        rc, out = run(["vm_stat"])
        m = re.search(r"Pages free:\s+(\d+)", out or "")
        pg = re.search(r"page size of (\d+) bytes", out or "")
        if m and pg:
            rec["free_bytes"] = int(m.group(1)) * int(pg.group(1))
    elif IS_WIN:
        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MEMSTAT(dwLength=ctypes.sizeof(MEMSTAT))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            rec.update(total_bytes=ms.ullTotalPhys, available_bytes=ms.ullAvailPhys, swap_total_bytes=ms.ullTotalPageFile - ms.ullTotalPhys)
    return rec


# ------------------------------------------------------------------------------------------------ PCI / GPUs / NPUs
def probe_pci_linux():
    devs = []
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        cls = (read(f"{d}/class") or "0x000000")[2:6]
        if cls not in PCI_CLASS:
            continue
        ven, dev = (read(f"{d}/vendor") or "0x0000")[2:], (read(f"{d}/device") or "0x0000")[2:]
        drv = os.path.basename(os.readlink(f"{d}/driver")) if os.path.islink(f"{d}/driver") else None
        rec = {"bdf": os.path.basename(d), "class": PCI_CLASS[cls], "class_code": cls, "vendor_id": ven, "device_id": dev,
               "vendor": PCI_VENDOR.get(ven, ven), "subsystem": f"{(read(f'{d}/subsystem_vendor') or '')[2:]}:{(read(f'{d}/subsystem_device') or '')[2:]}",
               "kernel_driver": drv, "numa_node": read_int(f"{d}/numa_node"), "local_cpulist": read(f"{d}/local_cpulist"),
               "link": {"max_speed": read(f"{d}/max_link_speed"), "max_width": read_int(f"{d}/max_link_width"),
                        "current_speed": read(f"{d}/current_link_speed"), "current_width": read_int(f"{d}/current_link_width")},
               "iommu_group": os.path.basename(os.readlink(f"{d}/iommu_group")) if os.path.islink(f"{d}/iommu_group") else None}
        rec["render_nodes"] = sorted(os.path.basename(p) for p in glob.glob(f"{d}/drm/renderD*"))
        rec["card_nodes"] = sorted(os.path.basename(p) for p in glob.glob(f"{d}/drm/card*"))
        rec["accel_nodes"] = sorted(os.path.basename(p) for p in glob.glob(f"{d}/accel/accel*"))
        lbl = read(f"{d}/label")
        if lbl:
            rec["label"] = lbl
        devs.append(rec)
    return devs


def pcie_gbps(speed, width):
    """Theoretical one-direction payload bandwidth of a PCIe link, GB/s."""
    if not speed or not width:
        return None
    m = re.match(r"([\d.]+)\s*GT/s", speed)
    if not m:
        return None
    gt = float(m.group(1))
    per_lane = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938, 64.0: 7.563}.get(gt, gt / 8 * 0.98)
    return round(per_lane * width, 1)


def nvidia_smi():
    exe = shutil.which("nvidia-smi") or ("C:/Windows/System32/nvidia-smi.exe" if IS_WIN else None)
    if not exe or not os.path.exists(exe):
        return None
    fields = ["index", "name", "uuid", "pci.bus_id", "driver_version", "memory.total", "memory.used", "memory.free", "compute_cap",
              "pcie.link.gen.max", "pcie.link.gen.current", "pcie.link.width.max", "pcie.link.width.current", "clocks.max.sm", "clocks.max.memory",
              "power.limit", "power.max_limit", "temperature.gpu", "pstate", "compute_mode", "display_active", "ecc.mode.current"]
    rc, out = run([exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"], timeout=30)
    if rc != 0:
        return {"error": f"nvidia-smi rc={rc}: {out.strip()[:200]}"}
    gpus = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        g = dict(zip(fields, vals))
        for k in ("memory.total", "memory.used", "memory.free"):
            g[k] = int(g[k]) * 1024 * 1024 if g.get(k, "").isdigit() else None
        gpus.append(g)
    return gpus


def probe_devices(bench_dir, python_ov):
    """GPUs and NPUs from PCI/sysfs, vendor tools and the ctypes probe. Returns (gpus, npus, raw_probe)."""
    gpus, npus, raw = [], [], {}
    pci = probe_pci_linux() if IS_LINUX else []
    raw["pci"] = pci
    # ctypes probe (CUDA driver API, Level Zero, OpenCL) as a subprocess
    rc, out = run([sys.executable, "-I", os.path.join(HERE, "device_probe.py")], timeout=120)
    probe = {}
    if rc == 0:
        try:
            probe = json.loads(out)
        except ValueError:
            probe = {"error": "device_probe.py printed invalid JSON"}
    else:
        probe = {"error": f"device_probe.py rc={rc}"}
    raw["device_probe"] = probe
    smi = nvidia_smi()
    raw["nvidia_smi"] = smi
    # ---- build GPU records from PCI (Linux) or vendor tools (others)
    if IS_LINUX:
        for p in pci:
            if p["class"] not in ("vga", "3d", "display_other"):
                continue
            g = {"vendor": p["vendor"], "pci": p, "name": None, "integrated": p["vendor"] == "Intel" and p["bdf"].endswith("00:02.0"),
                 "kernel_driver": p["kernel_driver"], "render_node": (p["render_nodes"] or [None])[0], "theoretical": {}, "reported": {}, "access": {}}
            if p["vendor"] == "AMD":
                base = f"/sys/bus/pci/devices/{p['bdf']}"
                g["reported"]["vram_total_bytes"] = read_int(f"{base}/mem_info_vram_total")
                g["reported"]["vram_used_bytes"] = read_int(f"{base}/mem_info_vram_used")
                g["reported"]["gtt_total_bytes"] = read_int(f"{base}/mem_info_gtt_total")
                g["integrated"] = (g["reported"]["vram_total_bytes"] or 0) < (2 << 30) and p["kernel_driver"] == "amdgpu"
                for n in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
                    props = dict(line.split() for line in (read(n, "") or "").splitlines() if len(line.split()) == 2)
                    if props.get("gfx_target_version") and props.get("simd_count") and props.get("location_id"):
                        g.setdefault("kfd_nodes", []).append({"gfx_target_version": props.get("gfx_target_version"), "simd_count": props.get("simd_count"),
                                                              "cu_per_simd_array": props.get("cu_per_simd_array"), "max_engine_clk_fcompute": props.get("max_engine_clk_fcompute"),
                                                              "array_count": props.get("array_count"), "simd_arrays_per_engine": props.get("simd_arrays_per_engine")})
                rc, out = run(["rocminfo"], timeout=30)
                if rc == 0:
                    g["reported"]["rocminfo_gfx"] = sorted(set(re.findall(r"gfx\d+[a-z]*", out)))
            if p["vendor"] == "Intel":
                base = f"/sys/bus/pci/devices/{p['bdf']}"
                for card in p["card_nodes"]:
                    g["reported"]["gt_max_mhz"] = read_int(f"/sys/class/drm/{card}/gt_max_freq_mhz") or read_int(f"/sys/class/drm/{card}/gt/gt0/rps_max_freq_mhz")
            if g["render_node"]:
                g["access"] = try_open(f"/dev/dri/{g['render_node']}")
            gpus.append(g)
    elif IS_MAC:
        rc, out = run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=60)
        try:
            for d in json.loads(out).get("SPDisplaysDataType", []):
                gpus.append({"vendor": "Apple" if "Apple" in d.get("sppci_model", "") else d.get("spdisplays_vendor"), "name": d.get("sppci_model"),
                             "integrated": True, "reported": {"cores": d.get("sppci_cores"), "metal": d.get("spdisplays_mtlgpufamilysupport")},
                             "theoretical": {}, "access": {"ok": True}})
        except (ValueError, AttributeError):
            pass
    elif IS_WIN:
        rc, out = run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion,PNPDeviceID,VideoProcessor | ConvertTo-Json"], timeout=60)
        try:
            j = json.loads(out)
            for d in (j if isinstance(j, list) else [j]):
                pnp = d.get("PNPDeviceID", "")
                m = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", pnp)
                gpus.append({"vendor": PCI_VENDOR.get(m.group(1).lower(), m.group(1)) if m else None, "name": d.get("Name"),
                             "pci": {"vendor_id": m.group(1).lower() if m else None, "device_id": m.group(2).lower() if m else None},
                             "reported": {"adapter_ram_bytes_win32": d.get("AdapterRAM"), "driver_version": d.get("DriverVersion")}, "theoretical": {}, "access": {}})
        except (ValueError, AttributeError, TypeError):
            pass
    # ---- enrich NVIDIA records with nvidia-smi and the driver-API probe
    cuda = probe.get("cuda", {}) if isinstance(probe, dict) else {}
    for g in gpus:
        if g["vendor"] != "NVIDIA":
            continue
        bdf = (g.get("pci") or {}).get("bdf", "")
        if isinstance(smi, list):
            for s in smi:
                if bdf and s.get("pci.bus_id", "").lower().endswith(bdf.lower()[-7:]) or (not bdf and len(smi) == 1):
                    g["name"] = s.get("name")
                    g["reported"].update(driver_version=s.get("driver_version"), vram_total_bytes=s.get("memory.total"), vram_used_bytes=s.get("memory.used"),
                                         compute_capability=s.get("compute_cap"), sm_clock_max_mhz=int(s["clocks.max.sm"]) if s.get("clocks.max.sm", "").isdigit() else None,
                                         mem_clock_max_mhz=int(s["clocks.max.memory"]) if s.get("clocks.max.memory", "").isdigit() else None,
                                         power_limit_w=s.get("power.limit"), power_max_limit_w=s.get("power.max_limit"),
                                         pcie_gen_max=s.get("pcie.link.gen.max"), pcie_width_max=s.get("pcie.link.width.max"),
                                         pcie_gen_current_idle=s.get("pcie.link.gen.current"), pcie_width_current_idle=s.get("pcie.link.width.current"),
                                         display_active=s.get("display_active"))
        for d in cuda.get("devices", []):
            if not bdf or d.get("pci_bdf", "").lower() == bdf.lower():
                g["name"] = g["name"] or d.get("name")
                at = d.get("attributes", {})
                g["reported"].update(sm_count=d.get("sm_count"), compute_capability=d.get("compute_capability"), l2_cache_bytes=at.get("l2_cache_bytes"),
                                     memory_bus_width_bits=at.get("memory_bus_width_bits"), memory_clock_mhz=(at.get("memory_clock_khz") or 0) // 1000 or None,
                                     vram_total_bytes=d.get("vram_total_bytes"), vram_free_bytes_with_context=d.get("vram_free_bytes_with_context"),
                                     cuda_driver_api_version=cuda.get("driver_api_version"), cluster_launch=bool(at.get("cluster_launch")),
                                     vmm_supported=bool(at.get("virtual_memory_management_supported")), pinned_mapped_host_alloc_ok=d.get("pinned_mapped_host_alloc_ok"),
                                     host_register_existing_memory_ok=d.get("host_register_existing_memory_ok"), integrated_attr=bool(at.get("integrated")),
                                     max_shared_memory_per_block_optin=at.get("max_shared_memory_per_block_optin"),
                                     max_shared_memory_per_sm=at.get("max_shared_memory_per_multiprocessor"), async_engines=at.get("async_engine_count"))
                g["theoretical"]["vram_gbps"] = d.get("vram_theoretical_gbps")
                g["measured"] = {"ctx_synchronize_us": d.get("ctx_synchronize_us_median"), "tiny_copy_roundtrip_us": d.get("tiny_copy_roundtrip_us_median"),
                                 "context_create_ms": d.get("context_create_ms")}
                g["access"] = d.get("access", g.get("access"))
        g["theoretical"]["pcie_gbps_one_direction"] = pcie_gbps((g.get("pci") or {}).get("link", {}).get("max_speed"), (g.get("pci") or {}).get("link", {}).get("max_width"))
    if isinstance(cuda, dict) and cuda.get("errors"):
        raw["cuda_errors"] = cuda["errors"]
    # ---- Intel iGPU / dGPU enrichment from Level Zero and OpenCL
    l0 = probe.get("level_zero", {}) if isinstance(probe, dict) else {}
    ocl = probe.get("opencl", {}) if isinstance(probe, dict) else {}
    for drv in l0.get("drivers", []):
        for d in drv.get("devices", []):
            if d.get("type") == "GPU":
                target = None
                for g in gpus:
                    if g["vendor"] == "Intel" and (not d.get("pci") or (g.get("pci") or {}).get("bdf", "").endswith(d["pci"]["bdf"][-7:])):
                        target = g
                        break
                if target is None:
                    target = {"vendor": "Intel", "name": d.get("name"), "integrated": d.get("integrated"), "reported": {}, "theoretical": {}, "access": d.get("access", {})}
                    gpus.append(target)
                target["name"] = target["name"] or d.get("name")
                target["integrated"] = d.get("integrated", target.get("integrated"))
                eu = d.get("eu", {})
                target["reported"].update(level_zero_driver=drv.get("driver_version"), eu_count=eu.get("total_eus"), eu_simd_width=eu.get("simd_width"),
                                          threads_per_eu=eu.get("threads_per_eu"), core_clock_mhz=d.get("core_clock_mhz"), slm_bytes=(d.get("compute") or {}).get("shared_local_memory_bytes"),
                                          subgroup_sizes=(d.get("compute") or {}).get("subgroup_sizes"), memories=d.get("memories"), module=d.get("module"),
                                          usm={"host_alloc": (d.get("usm_host_alloc_64mib") or {}).get("ok"), "shared_alloc": (d.get("usm_shared_alloc_64mib") or {}).get("ok"),
                                               "device_alloc": (d.get("device_alloc_64mib") or {}).get("ok"), "import_external_host_pointer": (d.get("import_external_host_pointer_1mib") or {}).get("ok"),
                                               "memory_access": d.get("memory_access")})
                if eu.get("total_eus") and d.get("core_clock_mhz"):
                    # Xe vector engine: SIMD width x 2 ops (FMA) per clock per EU for FP32; FP16 x2; dp4a int8 x4 (no XMX) or more with DPAS
                    fp32 = eu["total_eus"] * eu.get("simd_width", 8) * 2 * d["core_clock_mhz"] * 1e6 / 1e12
                    target["theoretical"].update(fp32_tflops=round(fp32, 2), fp16_tflops=round(fp32 * 2, 2),
                                                 int8_tops_dp4a=round(fp32 * 4, 1), has_xmx_dpas="dpas_xmx" in ((d.get("module") or {}).get("intel_dp") or []))
                target["measured"] = {"context_create_ms": d.get("context_create_ms")}
                target["access"] = d.get("access", target.get("access"))
            elif d.get("type") in ("VPU/NPU",):
                npus.append({"vendor": "Intel", "kind": "npu", "name": d.get("name"), "api": "level_zero", "level_zero_driver": drv.get("driver_version"),
                             "device_id": d.get("device_id"), "core_clock_mhz": d.get("core_clock_mhz"), "tiles_reported": (d.get("eu") or {}).get("slices"),
                             "usm": {"host_alloc": (d.get("usm_host_alloc_64mib") or {}).get("ok"), "shared_alloc": (d.get("usm_shared_alloc_64mib") or {}).get("ok"),
                                     "device_alloc": (d.get("device_alloc_64mib") or {}).get("ok"), "import_external_host_pointer_fn": drv.get("import_external_host_pointer_fn"),
                                     "memory_access": d.get("memory_access")},
                             "extensions": drv.get("extensions"), "access": d.get("access", {}), "measured": {"context_create_ms": d.get("context_create_ms")}})
    for plat in ocl.get("platforms", []):
        for d in plat.get("devices", []):
            for g in gpus:
                if g.get("name") and d.get("name") and (g["name"] in d["name"] or d["name"] in g["name"]):
                    g["reported"]["opencl"] = {"platform": plat.get("name"), "version": d.get("version"), "driver": d.get("driver_version"), "compute_units": d.get("max_compute_units"),
                                               "host_unified_memory": d.get("host_unified_memory"), "svm": d.get("svm"), "extensions_of_interest": d.get("extensions_of_interest")}
    if l0.get("errors"):
        raw["level_zero_errors"] = l0["errors"]
    # ---- NPUs from sysfs (Linux) when Level Zero was not reachable
    if IS_LINUX:
        for a in sorted(glob.glob("/sys/class/accel/accel*")):
            dev = f"{a}/device"
            drv = os.path.basename(os.readlink(f"{dev}/driver")) if os.path.islink(f"{dev}/driver") else None
            node = f"/dev/accel/{os.path.basename(a)}"
            rec = {"vendor": PCI_VENDOR.get((read(f"{dev}/vendor") or "0x")[2:], None), "kind": "npu", "api": "sysfs", "device_node": node, "kernel_driver": drv,
                   "pci_id": f"{(read(f'{dev}/vendor') or '0x')[2:]}:{(read(f'{dev}/device') or '0x')[2:]}", "access": try_open(node),
                   "sysfs": {k: read(f"{dev}/{k}") for k in ("npu_max_frequency_mhz", "npu_current_frequency_mhz", "npu_busy_time_us", "npu_memory_utilization") if os.path.exists(f"{dev}/{k}")}}
            if drv == "intel_vpu":
                rec["firmware_files"] = sorted(os.path.basename(f) for f in glob.glob("/lib/firmware/intel/vpu/*") + glob.glob("/usr/lib/firmware/intel/vpu/*"))
                rec["name"] = rec.get("name") or "Intel NPU (intel_vpu)"
            if drv == "amdxdna":
                rec["firmware_files"] = sorted(os.path.basename(f) for f in glob.glob("/lib/firmware/amdnpu/*/*"))
                rec["name"] = "AMD XDNA NPU (amdxdna)"
            match = next((n for n in npus if n.get("vendor") == rec["vendor"] and n.get("api") == "level_zero"), None)
            if match:
                match.update({k: v for k, v in rec.items() if k not in match or match[k] in (None, {}, [])})
                match["device_node"] = node
                match["kernel_driver"] = drv
            else:
                npus.append(rec)
        # Qualcomm Hexagon (fastrpc), Apple ANE and others
        for n in glob.glob("/dev/fastrpc-*"):
            npus.append({"vendor": "Qualcomm", "kind": "dsp/npu", "device_node": n, "api": "fastrpc", "access": try_open(n), "name": "Hexagon (fastrpc)"})
    if IS_MAC and platform.machine() == "arm64":
        npus.append({"vendor": "Apple", "kind": "ane", "name": "Apple Neural Engine", "api": "coreml_only",
                     "note": "no public kernel API; reachable only through CoreML models (see study section 7)", "access": {"ok": None}})
    if IS_WIN:
        rc, out = run(["powershell", "-NoProfile", "-Command", "Get-PnpDevice -PresentOnly | Where-Object { $_.Class -eq 'ComputeAccelerator' -or $_.FriendlyName -match 'NPU|AI Boost|Neural' } | Select-Object FriendlyName,InstanceId,Status | ConvertTo-Json"], timeout=60)
        try:
            j = json.loads(out) if out.strip() else []
            for d in (j if isinstance(j, list) else [j]):
                npus.append({"vendor": "Intel" if "VEN_8086" in d.get("InstanceId", "") else "AMD" if "VEN_1022" in d.get("InstanceId", "") else None,
                             "kind": "npu", "name": d.get("FriendlyName"), "api": "windows_pnp", "status": d.get("Status"), "access": {"ok": d.get("Status") == "OK"}})
        except (ValueError, AttributeError, TypeError):
            pass
    # ---- OpenVINO view of the Intel devices (optional interpreter)
    if python_ov and os.path.exists(python_ov):
        rc, out = run([python_ov, "-I", os.path.join(HERE, "ov_probe.py")], timeout=300)
        try:
            ovp = json.loads(out) if rc == 0 else {"error": f"rc={rc}"}
        except ValueError:
            ovp = {"error": "ov_probe.py printed invalid JSON"}
        raw["openvino"] = ovp
        for d in ovp.get("devices", []) if isinstance(ovp, dict) else []:
            props = d.get("properties", {})
            if d["name"].startswith("NPU"):
                tgt = next((n for n in npus if n.get("vendor") == "Intel"), None)
                if tgt is None:
                    tgt = {"vendor": "Intel", "kind": "npu", "name": props.get("FULL_DEVICE_NAME"), "access": {"ok": True}}
                    npus.append(tgt)
                tgt["openvino"] = {"device": d["name"], "full_name": props.get("FULL_DEVICE_NAME"), "platform": props.get("NPU_PLATFORM"), "driver": props.get("NPU_DRIVER_VERSION"),
                                   "compiler": props.get("NPU_COMPILER_VERSION"), "tiles": props.get("NPU_TILES"), "max_tiles": props.get("NPU_MAX_TILES"),
                                   "optimization_capabilities": props.get("OPTIMIZATION_CAPABILITIES"), "device_gops": props.get("DEVICE_GOPS"),
                                   "total_mem_bytes": props.get("NPU_DEVICE_TOTAL_MEM_SIZE"), "alloc_mem_bytes": props.get("NPU_DEVICE_ALLOC_MEM_SIZE")}
            elif d["name"].startswith("GPU"):
                for g in gpus:
                    if g["vendor"] == "Intel":
                        g["reported"]["openvino"] = {"device": d["name"], "full_name": props.get("FULL_DEVICE_NAME"), "uarch": props.get("GPU_UARCH_VERSION"),
                                                     "execution_units": props.get("GPU_EXECUTION_UNITS_COUNT"), "optimization_capabilities": props.get("OPTIMIZATION_CAPABILITIES"),
                                                     "device_gops": props.get("DEVICE_GOPS"), "total_mem_bytes": props.get("GPU_DEVICE_TOTAL_MEM_SIZE")}
    return gpus, npus, raw


# ------------------------------------------------------------------------------------------------ storage
def probe_storage(path, scratch):
    rec = {"path": path, "errors": []}
    try:
        st = os.statvfs(path)
        rec.update(fs_total_bytes=st.f_blocks * st.f_frsize, fs_free_bytes=st.f_bavail * st.f_frsize)
    except OSError as e:
        rec["errors"].append(f"statvfs: {e}")
    if IS_LINUX:
        rc, out = run(["findmnt", "-J", "-T", path, "-o", "SOURCE,TARGET,FSTYPE,OPTIONS"])
        src = None
        if rc == 0:
            try:
                fs = json.loads(out)["filesystems"][0]
                rec.update(mount_source=fs.get("source"), mount_target=fs.get("target"), fstype=fs.get("fstype"), mount_options=fs.get("options"))
                src = fs.get("source")
            except (ValueError, KeyError, IndexError):
                pass
        # resolve the block device chain: dm (LUKS / LVM) -> physical disks
        chain, phys = [], []
        if src and src.startswith("/dev/"):
            try:
                real = os.path.realpath(src)
                name = os.path.basename(real)
                todo = [name]
                while todo:
                    n = todo.pop()
                    sysb = f"/sys/class/block/{n}"
                    dmuuid = read(f"{sysb}/dm/uuid")
                    if dmuuid:
                        kind = "luks/dm-crypt" if dmuuid.startswith("CRYPT") else "lvm" if dmuuid.startswith("LVM") else "dm"
                        chain.append({"device": n, "kind": kind, "dm_name": read(f"{sysb}/dm/name")})
                        todo.extend(os.listdir(f"{sysb}/slaves") if os.path.isdir(f"{sysb}/slaves") else [])
                    else:
                        disk = n
                        if not os.path.exists(f"/sys/class/block/{n}/queue"):
                            disk = os.path.basename(os.path.dirname(os.path.realpath(sysb)))
                        q = f"/sys/class/block/{disk}/queue"
                        phys.append({"device": n, "disk": disk, "model": read(f"/sys/class/block/{disk}/device/model"), "rotational": read(f"{q}/rotational") == "1",
                                     "scheduler": read(f"{q}/scheduler"), "logical_block_bytes": read_int(f"{q}/logical_block_size"),
                                     "max_sectors_kb": read_int(f"{q}/max_sectors_kb"), "nr_requests": read_int(f"{q}/nr_requests"),
                                     "size_bytes": (read_int(f"/sys/class/block/{disk}/size") or 0) * 512,
                                     "transport": "nvme" if disk.startswith("nvme") else "sata/scsi" if disk.startswith("sd") else "mmc" if disk.startswith("mmcblk") else "other",
                                     "nvme_firmware": read(f"/sys/class/block/{disk}/device/firmware_rev")})
            except OSError as e:
                rec["errors"].append(f"block chain: {e}")
        rec["device_chain"] = chain
        rec["physical_disks"] = phys
        rec["encrypted"] = any(c["kind"] == "luks/dm-crypt" for c in chain)
        rec["lvm"] = any(c["kind"] == "lvm" for c in chain)
        # O_DIRECT test on this filesystem (inside the --scratch dir; file removed afterwards)
        rec["o_direct"] = test_o_direct(scratch)
    elif IS_MAC:
        rc, out = run(["diskutil", "info", path])
        for key in ("Device Node", "File System Personality", "Device / Media Name", "Solid State", "Protocol", "FileVault"):
            m = re.search(rf"{key}:\s+(.+)", out or "")
            if m:
                rec[key.lower().replace(" / ", "_").replace(" ", "_")] = m.group(1).strip()
        rec["o_direct"] = {"supported": None, "note": "macOS has no O_DIRECT; F_NOCACHE is the equivalent (not tested)"}
    elif IS_WIN:
        drive = os.path.splitdrive(os.path.abspath(path))[0]
        rc, out = run(["powershell", "-NoProfile", "-Command", f"Get-Volume -DriveLetter {drive[0]} | Select FileSystemType,Size,SizeRemaining | ConvertTo-Json"], timeout=60)
        try:
            rec["volume"] = json.loads(out)
        except ValueError:
            pass
        rc, out = run(["powershell", "-NoProfile", "-Command", "Get-PhysicalDisk | Select FriendlyName,MediaType,BusType,Size | ConvertTo-Json"], timeout=60)
        try:
            rec["physical_disks"] = json.loads(out)
        except ValueError:
            pass
        rec["o_direct"] = {"supported": None, "note": "Windows uses FILE_FLAG_NO_BUFFERING (not tested)"}
    return rec


def test_o_direct(scratch):
    if not hasattr(os, "O_DIRECT"):
        return {"supported": False, "reason": "os.O_DIRECT missing on this platform"}
    os.makedirs(scratch, exist_ok=True)
    p = os.path.join(scratch, f"odirect_test_{os.getpid()}.bin")
    try:
        with open(p, "wb") as f:
            f.write(os.urandom(1 << 20))
            f.flush()
            os.fsync(f.fileno())
        fd = os.open(p, os.O_RDONLY | os.O_DIRECT)
        try:
            buf = mmap.mmap(-1, 1 << 20)  # page-aligned buffer
            n = os.readv(fd, [buf])
            return {"supported": True, "bytes_read": n, "note": "O_DIRECT open + 1 MiB aligned read succeeded on the --storage-path filesystem"}
        finally:
            os.close(fd)
    except OSError as e:
        return {"supported": False, "errno": e.errno, "reason": e.strerror, "note": "O_DIRECT reads fail here; SSD expert tiers must use buffered reads + fadvise"}
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------ SDKs
def find_libs(patterns):
    found = []
    dirs = ["/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/local/lib", "/opt/rocm/lib", "/usr/local/cuda/lib64"]
    dirs += [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    for d in dirs:
        for pat in patterns:
            found += glob.glob(os.path.join(d, pat))
    return sorted(set(found))


def probe_sdks(python_ov):
    rec = {}
    # compilers / build tools
    rec["compilers"] = {k: which_version(k) for k in ("gcc", "g++", "clang", "clang++", "cmake", "ninja", "make", "icpx", "hipcc", "nvcc")}
    # CUDA toolkit(s)
    cuda = {"toolkits": []}
    cands = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"] + sorted(glob.glob("/usr/local/cuda-*")) + sorted(glob.glob("/opt/cuda*"))
    if IS_WIN:
        cands += sorted(glob.glob("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*"))
    seen = set()
    for c in cands:
        if not c or not os.path.isdir(c):
            continue
        real = os.path.realpath(c)
        if real in seen:
            continue
        seen.add(real)
        nvcc = os.path.join(real, "bin", "nvcc.exe" if IS_WIN else "nvcc")
        ver = None
        if os.path.exists(nvcc):
            rc, out = run([nvcc, "--version"])
            m = re.search(r"release (\d+\.\d+)", out or "")
            ver = m.group(1) if m else None
        vj = read(os.path.join(real, "version.json"))
        cccl = None
        if vj:
            try:
                j = json.loads(vj)
                cccl = (j.get("cuda_cccl") or {}).get("version")
                ver = ver or (j.get("cuda") or {}).get("version")
            except ValueError:
                pass
        cuda["toolkits"].append({"path": c, "realpath": real, "nvcc": nvcc if os.path.exists(nvcc) else None, "version": ver, "bundled_cccl": cccl,
                                 "has_fp4_header": os.path.exists(os.path.join(real, "include", "cuda_fp4.h")),
                                 "has_cublasLt": bool(glob.glob(os.path.join(real, "lib64", "libcublasLt*")) or glob.glob(os.path.join(real, "lib", "x64", "cublasLt*")))})
    cuda["libcuda"] = find_libs(["libcuda.so*"]) if not IS_WIN else ["nvcuda.dll" if os.path.exists("C:/Windows/System32/nvcuda.dll") else None]
    cuda["libnvidia_ml"] = find_libs(["libnvidia-ml.so*"])
    rec["cuda"] = cuda
    # ROCm
    rocm = {"installs": []}
    for c in sorted(glob.glob("/opt/rocm*")) + ([os.environ["ROCM_PATH"]] if os.environ.get("ROCM_PATH") else []):
        if os.path.isdir(c):
            rocm["installs"].append({"path": c, "version": read(os.path.join(c, ".info", "version")), "hipcc": os.path.exists(os.path.join(c, "bin", "hipcc")),
                                     "rocwmma": os.path.isdir(os.path.join(c, "include", "rocwmma")), "hipblaslt": bool(glob.glob(os.path.join(c, "lib", "libhipblaslt*")))})
    rocm["kfd_present"] = os.path.exists("/dev/kfd")
    rec["rocm"] = rocm
    # oneAPI / SYCL
    one = {"root": os.environ.get("ONEAPI_ROOT"), "setvars": [p for p in ("/opt/intel/oneapi/setvars.sh", "C:/Program Files (x86)/Intel/oneAPI/setvars.bat") if os.path.exists(p)],
           "compiler_versions": sorted(os.path.basename(p) for p in glob.glob("/opt/intel/oneapi/compiler/*") if re.match(r"\d", os.path.basename(p))),
           "icpx_on_path": shutil.which("icpx") is not None, "fpga_support_package": bool(glob.glob("/opt/intel/oneapi/compiler/*/opt/oclfpga") or glob.glob("/opt/intel/oneapi/fpga*")),
           "local": sorted(glob.glob(os.path.join(os.environ.get("LLAMA_OPTIMIZER_SDK_DIR", os.path.join(os.getcwd(), "sdk")), "oneapi*")))}
    rec["oneapi"] = one
    # Level Zero and Intel compute runtime
    rec["level_zero"] = {"loader": find_libs(["libze_loader.so*"]) if not IS_WIN else [p for p in ("C:/Windows/System32/ze_loader.dll",) if os.path.exists(p)],
                         "intel_gpu": find_libs(["libze_intel_gpu.so*"]), "intel_npu": find_libs(["libze_intel_npu.so*"]),
                         "npu_compiler": find_libs(["libopenvino_intel_npu_compiler*.so*", "libnpu_driver_compiler*.so*"]), "igc": find_libs(["libigc.so*", "libigdfcl.so*"])}
    # OpenVINO
    ovr = {"system_libs": find_libs(["libopenvino.so*"]), "env": {k: os.environ.get(k) for k in ("INTEL_OPENVINO_DIR", "OPENVINO_DIR", "OpenVINO_DIR") if os.environ.get(k)},
           "python": None}
    if python_ov and os.path.exists(python_ov):
        rc, out = run([python_ov, "-I", "-c", "import openvino as ov, sys; print(ov.__version__); print(','.join(ov.Core().available_devices))"], timeout=120)
        lines = (out or "").strip().splitlines()
        ovr["python"] = {"interpreter": python_ov, "version": lines[0] if lines else None, "devices": lines[1].split(",") if len(lines) > 1 else [], "rc": rc}
    rec["openvino"] = ovr
    # OpenCL and Vulkan
    rec["opencl"] = {"icds": sorted(glob.glob("/etc/OpenCL/vendors/*.icd")), "libOpenCL": find_libs(["libOpenCL.so*"])}
    vk = {"icds": sorted(glob.glob("/usr/share/vulkan/icd.d/*.json") + glob.glob("/etc/vulkan/icd.d/*.json") + glob.glob(os.path.expanduser("~/.local/share/vulkan/icd.d/*.json"))),
          "glslc": shutil.which("glslc"), "vulkaninfo": shutil.which("vulkaninfo"), "shaderc": find_libs(["libshaderc*.so*"]), "libvulkan": find_libs(["libvulkan.so*"])}
    if vk["vulkaninfo"]:
        rc, out = run([vk["vulkaninfo"], "--summary"], timeout=60)
        vk["summary_devices"] = re.findall(r"deviceName\s*=\s*(.+)", out or "")
        vk["summary_api_versions"] = re.findall(r"apiVersion\s*=\s*(\S+)", out or "")
    rec["vulkan"] = vk
    # Metal (macOS)
    if IS_MAC:
        rc, out = run(["xcrun", "-sdk", "macosx", "metal", "--version"])
        rec["metal"] = {"compiler": (out or "").strip().splitlines()[0] if out else None, "available": True}
    # FPGA
    rec["fpga"] = {"xilinx_xrt": [p for p in (os.environ.get("XILINX_XRT"), "/opt/xilinx/xrt") if p and os.path.isdir(p)], "xbutil": shutil.which("xbutil"),
                   "intel_fpga_oneapi": one["fpga_support_package"], "aocl": shutil.which("aocl"), "quartus": shutil.which("quartus_sh"),
                   "pci_fpga_devices": [p["bdf"] for p in (probe_pci_linux() if IS_LINUX else []) if p["vendor"] in ("Xilinx/AMD", "Altera/Intel")]}
    # Python / uv
    rec["python"] = {"executable": sys.executable, "version": platform.python_version(), "uv": shutil.which("uv")}
    return rec


# ------------------------------------------------------------------------------------------------ measurements
def build_bench(bench_src, bench_dir, nvcc_arch, log):
    """Build the micro-benchmarks from bench_src into bench_dir (only when --build-bench is given)."""
    built = {}
    os.makedirs(bench_dir, exist_ok=True)
    gcc = shutil.which("gcc") or shutil.which("cc")
    nvcc = shutil.which("nvcc") or next((t for t in ("/usr/local/cuda/bin/nvcc",) if os.path.exists(t)), None)
    jobs = []
    if gcc:
        jobs += [("ramread", "ramread.c", [gcc, "-O3", "-fopenmp"]), ("ssdread", "ssdread.c", [gcc, "-O2", "-pthread"]),
                 ("cpu_dot", "cpu_dot.c", [gcc, "-O3", "-march=native", "-fopenmp"])]
    if nvcc and nvcc_arch:
        jobs.append(("membw", "membw.cu", [nvcc, "-O3", f"-arch=sm_{nvcc_arch}"]))
        jobs.append(("paths", "paths.cu", [nvcc, "-O3", "-std=c++17", f"-arch=sm_{nvcc_arch}"]))
    for name, src, cc in jobs:
        srcp, exe = os.path.join(bench_src, src), os.path.join(bench_dir, name)
        if not os.path.exists(srcp):
            built[name] = "source missing"
            continue
        if os.path.exists(exe) and os.path.getmtime(exe) >= os.path.getmtime(srcp):
            built[name] = "up to date"
            continue
        cmd = cc + ["-o", exe, srcp] + (["-lpthread"] if name in ("cpu_dot", "paths") else [])
        try:
            p = subprocess.run(cmd, cwd=bench_dir, capture_output=True, text=True, timeout=600)
            built[name] = "built" if p.returncode == 0 else f"failed: {p.stderr.strip()[:300]}"
        except (OSError, subprocess.TimeoutExpired) as e:
            built[name] = f"failed: {e}"
    log.append({"build_bench": built})
    return built


def measure_ram(bench_dir, mode, cpu):
    rec = {"method": None, "read_gbps_by_threads": {}, "errors": []}
    exe = os.path.join(bench_dir, "ramread" + (".exe" if IS_WIN else ""))
    mib = 2048 if mode == "quick" else 4096
    if os.path.exists(exe):
        rc, out = run([exe, str(mib)], timeout=600)
        if rc == 0:
            rec["method"] = "bench/ramread (OpenMP xor-reduce read, best of 5)"
            for m in re.finditer(r"RAM read,\s*(\d+) threads:\s*([\d.]+) GB/s", out):
                rec["read_gbps_by_threads"][m.group(1)] = float(m.group(2))
            rec["read_gbps_max"] = max(rec["read_gbps_by_threads"].values()) if rec["read_gbps_by_threads"] else None
            return rec
        rec["errors"].append(f"ramread rc={rc}")
    # Pure-Python fallback: memcpy bandwidth with one process per CPU (counts bytes read; the copy also writes)
    try:
        import multiprocessing as mp
        n = min(os.cpu_count() or 1, 16)
        size = 256 << 20

        def worker(q):
            a = bytearray(size)
            best = 0.0
            for _ in range(3):
                t = time.perf_counter()
                b = bytes(a)
                dt = time.perf_counter() - t
                best = max(best, size / dt / 1e9)
                del b
            q.put(best)
        res = {}
        for threads in sorted({1, max(1, n // 4), max(1, n // 2), n}):
            q = mp.Queue()
            ps = [mp.Process(target=worker, args=(q,)) for _ in range(threads)]
            [p.start() for p in ps]
            vals = [q.get(timeout=120) for _ in ps]
            [p.join() for p in ps]
            res[str(threads)] = round(sum(vals), 1)
        rec["method"] = "python memcpy fallback (bytes copy per process; read+write traffic, so the true read bandwidth is higher)"
        rec["read_gbps_by_threads"] = res
        rec["read_gbps_max"] = max(res.values())
    except Exception as e:  # noqa: BLE001
        rec["errors"].append(f"python fallback: {e}")
    return rec


def measure_cpu_dot(bench_dir, cpu, mode):
    exe = os.path.join(bench_dir, "cpu_dot")
    if not os.path.exists(exe) or not IS_LINUX:
        return {"available": False, "reason": "cpu_dot binary missing (build with --build-bench) or not Linux"}
    hy = cpu.get("hybrid", {})
    sets = []

    def fmt(lst):
        return ",".join(str(c) for c in lst)
    allc = sorted(set(hy.get("p_cores", []) + hy.get("e_cores", []) + hy.get("lp_e_cores", [])))
    if hy.get("p_cores"):
        sets.append(fmt(hy["p_cores"]))
    if hy.get("e_cores"):
        sets.append(fmt(hy["e_cores"]))
    if allc:
        sets.append(fmt(allc))
    if not sets:
        sets = [f"0-{(os.cpu_count() or 1) - 1}"]
    env = dict(os.environ, CPU_DOT_SECONDS="0.7" if mode == "quick" else "2.0")
    rc, out = run([exe, *sets], timeout=600, env=env)
    rows = []
    for line in (out or "").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    label = {}
    if hy.get("p_cores"):
        label[fmt(hy["p_cores"])] = "p_cores"
    if hy.get("e_cores"):
        label[fmt(hy["e_cores"])] = "e_cores"
    if allc:
        label[fmt(allc)] = "all_cores"
    for r in rows:
        r["set_label"] = label.get(r.get("set"), r.get("set"))
    return {"available": rc == 0, "method": "bench/cpu_dot: u8 x s8 dot, 1 MAC = 2 ops; l2 = 256 KiB block, ram = 64 MiB block per thread", "rows": rows}


def measure_gpu(bench_dir, mode, gpus):
    exe = os.path.join(bench_dir, "membw" + (".exe" if IS_WIN else ""))
    if not os.path.exists(exe):
        return {"available": False, "reason": "membw binary missing (build with --build-bench; needs nvcc)"}
    if not any(g.get("vendor") == "NVIDIA" for g in gpus):
        return {"available": False, "reason": "no NVIDIA GPU"}
    mib = 1024 if mode == "quick" else 2048
    rc, out = run([exe, str(mib)], timeout=600)
    if rc != 0:
        return {"available": False, "reason": f"membw rc={rc}: {out[:200]}"}
    rec = {"available": True, "method": f"bench/membw {mib} MiB (streaming read kernel, D2D memcpy, H2D/D2H pinned and pageable)", "raw": out.strip().splitlines()}
    m = re.search(r"SMs (\d+), L2 (\d+) MiB, bus (\d+) bit, mem clock (\d+) MHz", out)
    if m:
        rec.update(sm_count=int(m.group(1)), l2_mib=int(m.group(2)), bus_bits=int(m.group(3)), mem_clock_mhz=int(m.group(4)))
    m = re.search(r"free (\d+) MiB of (\d+) MiB", out)
    if m:
        rec.update(vram_free_mib_with_context=int(m.group(1)), vram_total_mib=int(m.group(2)))
    m = re.search(r"VRAM read.*median ([\d.]+) GB/s, max ([\d.]+) GB/s", out)
    if m:
        rec.update(vram_read_gbps=float(m.group(1)), vram_read_gbps_peak=float(m.group(2)))
    m = re.search(r"D2D copy.*median ([\d.]+) GB/s", out)
    if m:
        rec["vram_d2d_gbps"] = float(m.group(1))
    for kind in ("pinned", "pageable"):
        m = re.search(rf"RAM->VRAM {kind}\s*: median ([\d.]+) GB/s \| VRAM->RAM {kind}\s*: median ([\d.]+) GB/s", out)
        if m:
            rec[f"h2d_{kind}_gbps"] = float(m.group(1))
            rec[f"d2h_{kind}_gbps"] = float(m.group(2))
    return rec


def measure_paths(bench_dir, mode, ssd_file, gpus):
    """The transfer paths of an offloaded model (bench/paths): SSD->RAM and SSD->VRAM with O_DIRECT, expert-sized
    pinned RAM->VRAM copies, and RAM->VRAM while 8 CPU threads stream RAM (and the CPU rate during the copies)."""
    exe = os.path.join(bench_dir, "paths")
    if not os.path.exists(exe):
        return {"available": False, "reason": "paths binary missing (build with --build-bench; needs nvcc)"}
    if not any(g.get("vendor") == "NVIDIA" for g in gpus):
        return {"available": False, "reason": "no NVIDIA GPU"}
    if not ssd_file or not os.path.exists(ssd_file):
        return {"available": False, "reason": "no --ssd-file (a large file on the model storage path)"}
    rc, out = run([exe, ssd_file, "1024" if mode == "quick" else "2048"], timeout=1800)
    if rc != 0:
        return {"available": False, "reason": f"paths rc={rc}: {(out or '')[:200]}"}
    rec = {"available": True, "file": ssd_file, "method": "bench/paths (O_DIRECT reads into pinned buffers, cudaMemcpyAsync "
           "overlapped with the next read; pinned copies of 1-8 MiB; 8 CPU threads streaming 1 GiB during copies)",
           "raw": out.strip().splitlines(), "gbps": {}, "us_per_copy": {}}
    for line in rec["raw"]:
        m = re.match(r"(.+?)\s{2,}(-?[\d.]+) GB/s(?:\s+([\d.]+) us/copy)?", line)
        if m:
            rec["gbps"][m.group(1).strip()] = float(m.group(2))
            if m.group(3):
                rec["us_per_copy"][m.group(1).strip()] = float(m.group(3))
    return rec


def measure_ssd(bench_dir, mode, ssd_file, scratch):
    rec = {"available": False}
    if not ssd_file or not os.path.exists(ssd_file):
        rec["reason"] = "no --ssd-file given (a large read-only file on the target filesystem, e.g. a GGUF)"
        return rec
    size = os.path.getsize(ssd_file)
    rec.update(available=True, file=ssd_file, file_bytes=size)
    if mode == "full" and os.path.exists(os.path.join(bench_dir, "ssdread")) and IS_LINUX:
        rc, out = run([os.path.join(bench_dir, "ssdread"), ssd_file], timeout=1800)
        rec["method"] = "bench/ssdread (posix_fadvise DONTNEED before each test; pread and mmap patterns)"
        rec["raw"] = (out or "").strip().splitlines()
        for line in rec["raw"]:
            m = re.match(r"(.+?)\s{2,}([\d.]+) GB/s", line)
            if m:
                rec.setdefault("gbps", {})[m.group(1).strip()] = float(m.group(2))
        return rec
    # quick: Python threads with pread (releases the GIL). Drop the page cache for the file first (no root needed).
    try:
        fd = os.open(ssd_file, os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        rec["method"] = "python os.pread after posix_fadvise(DONTNEED): sequential 1 thread x 16 MiB, random 8 threads x 1 MiB"
        total = min(size, 512 << 20)
        t = time.perf_counter()
        off = 0
        while off < total:
            os.pread(fd, 16 << 20, off)
            off += 16 << 20
        rec["cold_sequential_1thread_gbps"] = round(total / (time.perf_counter() - t) / 1e9, 2)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        import random
        nblk = size // (1 << 20)
        blocks = random.Random(42).sample(range(nblk), min(nblk, 512))
        parts = [blocks[i::8] for i in range(8)]

        def w(bl):
            for b in bl:
                os.pread(fd, 1 << 20, b << 20)
        t = time.perf_counter()
        th = [threading.Thread(target=w, args=(p,)) for p in parts]
        [x.start() for x in th]
        [x.join() for x in th]
        rec["cold_random_1mib_8threads_gbps"] = round(len(blocks) * (1 << 20) / (time.perf_counter() - t) / 1e9, 2)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError as e:
        rec["error"] = str(e)
    return rec


def measure_igpu_zero_copy(mode, bench_dir, gpus):
    """OpenCL probe: can the integrated GPU read ordinary process memory in place, and how fast, alone and while the
    CPU saturates the RAM bus (the shared-bus question of the design study)."""
    if not any(g.get("integrated") for g in gpus):
        return {"available": False, "reason": "no integrated GPU"}
    script = os.path.join(HERE, "ocl_probe.py")
    mib = "512" if mode == "quick" else "1024"
    out = {"available": True, "method": "hwdetect/ocl_probe.py (CL_MEM_USE_HOST_PTR over page-aligned anonymous memory; streaming read and int8 dot kernels)"}
    rc, txt = run([sys.executable, "-I", script, "--mib", mib, "--reps", "7" if mode == "quick" else "15"], timeout=900)
    try:
        out["alone"] = [d for d in json.loads(txt)["devices"] if "skipped" not in d]
    except (ValueError, KeyError):
        out["alone"] = {"error": f"rc={rc}"}
    ramread = os.path.join(bench_dir, "ramread")
    if os.path.exists(ramread):
        rc, txt = run([sys.executable, "-I", script, "--mib", mib, "--reps", "7", "--contention", f"{ramread} 4096"], timeout=900)
        try:
            out["with_cpu_ram_contention"] = [d for d in json.loads(txt)["devices"] if "skipped" not in d]
        except (ValueError, KeyError):
            out["with_cpu_ram_contention"] = {"error": f"rc={rc}"}
    return out


def measure_openvino(python_ov, mode, cache_dir, npus, gpus):
    if not python_ov or not os.path.exists(python_ov):
        return {"available": False, "reason": "no --openvino-python interpreter"}
    devs = []
    if any(n.get("vendor") == "Intel" and (n.get("access") or {}).get("ok") for n in npus):
        devs.append("NPU")
    if any(g.get("vendor") == "Intel" for g in gpus):
        devs.append("GPU")
    if not devs:
        return {"available": False, "reason": "no accessible Intel NPU or GPU"}
    cmd = [python_ov, "-I", os.path.join(HERE, "ov_probe.py"), "--bench", mode, "--devices", ",".join(devs)]
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cmd += ["--cache-dir", cache_dir]
    rc, out = run(cmd, timeout=3600)
    try:
        j = json.loads(out)
    except ValueError:
        return {"available": False, "reason": f"ov_probe rc={rc}, invalid JSON"}
    return {"available": True, "method": "hwdetect/ov_probe.py --bench (synthetic matmuls, weights as Constant and as Parameter)", "bench": j.get("bench"), "errors": j.get("errors")}


# ------------------------------------------------------------------------------------------------ fingerprint and main
def fingerprint(profile):
    ident = {
        "cpu": [profile["cpu"].get("model"), profile["cpu"].get("physical_cores"), profile["cpu"].get("logical_cpus"), sorted(profile["cpu"].get("flags", []))],
        "mem_gib": round((profile["memory"].get("total_bytes") or 0) / 2**30),
        "gpus": [[g.get("vendor"), g.get("name"), (g.get("pci") or {}).get("device_id"), g["reported"].get("driver_version") or g["reported"].get("level_zero_driver"),
                  g["reported"].get("vram_total_bytes"), (g.get("pci") or {}).get("link", {}).get("max_speed"), (g.get("pci") or {}).get("link", {}).get("max_width")] for g in profile["gpus"]],
        "npus": [[n.get("vendor"), n.get("name"), n.get("level_zero_driver"), n.get("kernel_driver")] for n in profile["npus"]],
        "os": [profile["os"].get("system"), profile["os"].get("release")],
        "sdks": [[t.get("version") for t in profile["sdks"]["cuda"]["toolkits"]], [r.get("version") for r in profile["sdks"]["rocm"]["installs"]],
                 (profile["sdks"]["openvino"].get("python") or {}).get("version")],
        "storage": [d.get("model") for d in profile["storage"].get("physical_disks", [])],
    }
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="profile JSON to write (keep it outside the source tree: it holds host and user names)")
    ap.add_argument("--measure", choices=["none", "quick", "full"], default="none")
    ap.add_argument("--work-dir", default=os.environ.get("LLAMA_OPTIMIZER_HOME", ""),
                    help="work directory for built benchmarks and scratch files (default: $LLAMA_OPTIMIZER_HOME)")
    ap.add_argument("--bench-src", default=os.path.join(os.path.dirname(HERE), "bench"), help="benchmark sources (tools/optimizer/bench)")
    ap.add_argument("--bench-dir", default="", help="where the micro-benchmark binaries live (default: <work-dir>/bench)")
    ap.add_argument("--build-bench", action="store_true", help="compile missing/outdated benchmarks from --bench-src into --bench-dir")
    ap.add_argument("--ssd-file", default="", help="large read-only file on the target filesystem for the cold-read test")
    ap.add_argument("--openvino-python", default=os.environ.get("LLAMA_OPTIMIZER_OPENVINO_PYTHON", ""),
                    help="interpreter with the openvino wheel (for NPU/iGPU probes); ignored if missing")
    ap.add_argument("--ov-bench", choices=["auto", "none"], default="auto", help="run the OpenVINO matmul micro-benchmarks when --measure is on")
    ap.add_argument("--scratch", default="", help="writable scratch dir (default: <work-dir>/scratch)")
    ap.add_argument("--cache", default="", help="previous profile; reuse its measurements if the hardware fingerprint matches")
    ap.add_argument("--storage-path", default=os.getcwd(), help="path whose filesystem/disk is profiled (where the models will live)")
    args = ap.parse_args()
    if not args.work_dir:
        args.work_dir = os.path.dirname(os.path.abspath(args.out))
    args.bench_dir = args.bench_dir or os.path.join(args.work_dir, "bench")
    args.scratch = args.scratch or os.path.join(args.work_dir, "scratch")
    args.openvino_python = args.openvino_python or ""
    t_start = time.time()
    log = []
    profile = {"schema": SCHEMA, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv[1:], "warnings": []}
    profile["os"] = probe_os()
    profile["access"] = probe_access()
    profile["cpu"] = probe_cpu()
    profile["memory"] = probe_memory()
    python_ov = args.openvino_python if args.openvino_python and os.path.exists(args.openvino_python) else None
    gpus, npus, raw = probe_devices(args.bench_dir, python_ov)
    profile["gpus"], profile["npus"], profile["raw_probes"] = gpus, npus, raw
    profile["storage"] = probe_storage(args.storage_path, args.scratch)
    profile["sdks"] = probe_sdks(python_ov)
    profile["fingerprint"] = fingerprint(profile)
    if not any((g.get("access") or {}).get("ok") for g in gpus) and gpus:
        profile["warnings"].append("no GPU could be opened by this user; see gpus[*].access.reason")
    for n in npus:
        if (n.get("access") or {}).get("ok") is False:
            profile["warnings"].append(f"NPU {n.get('name')} not accessible: {(n.get('access') or {}).get('reason')}")
    if (profile["cpu"].get("hybrid") or {}).get("e_cores") and not profile["cpu"].get("smt_active", True):
        profile["warnings"].append("hybrid CPU without SMT: llama.cpp's default thread count undercounts (common.cpp assumes hyperthreading); the planner must pass -t")
    # measurements
    meas = {"mode": args.measure, "reused_from_cache": False}
    if args.measure != "none":
        cached = None
        if args.cache and os.path.exists(args.cache):
            try:
                with open(args.cache) as f:
                    prev = json.load(f)
                if prev.get("fingerprint") == profile["fingerprint"] and (prev.get("measurements") or {}).get("mode") in (args.measure, "full"):
                    cached = prev["measurements"]
            except (OSError, ValueError):
                pass
        if cached:
            meas = dict(cached, reused_from_cache=True, cache_file=args.cache)
        else:
            if args.build_bench:
                cc = next((g["reported"].get("compute_capability") for g in gpus if g.get("vendor") == "NVIDIA" and g["reported"].get("compute_capability")), None)
                build_bench(args.bench_src, args.bench_dir, cc.replace(".", "") if cc else None, log)
            t0 = time.time()
            meas["ram"] = measure_ram(args.bench_dir, args.measure, profile["cpu"])
            meas["cpu_dot"] = measure_cpu_dot(args.bench_dir, profile["cpu"], args.measure)
            meas["gpu"] = measure_gpu(args.bench_dir, args.measure, gpus)
            meas["ssd"] = measure_ssd(args.bench_dir, args.measure, args.ssd_file, args.scratch)
            meas["paths"] = measure_paths(args.bench_dir, args.measure, args.ssd_file, gpus)
            meas["igpu_zero_copy"] = measure_igpu_zero_copy(args.measure, args.bench_dir, gpus)
            if args.ov_bench == "auto":
                meas["openvino"] = measure_openvino(python_ov, args.measure, os.path.join(args.scratch, "ov_cache"), npus, gpus)
            meas["seconds"] = round(time.time() - t0, 1)
            meas["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        # fold headline measured numbers into the device records (tagged measured)
        gm = meas.get("gpu") or {}
        for g in gpus:
            if g.get("vendor") == "NVIDIA" and gm.get("available"):
                g.setdefault("measured", {}).update(vram_read_gbps=gm.get("vram_read_gbps"), vram_read_gbps_peak=gm.get("vram_read_gbps_peak"), vram_d2d_gbps=gm.get("vram_d2d_gbps"),
                                                    h2d_pinned_gbps=gm.get("h2d_pinned_gbps"), h2d_pageable_gbps=gm.get("h2d_pageable_gbps"), d2h_pinned_gbps=gm.get("d2h_pinned_gbps"),
                                                    d2h_pageable_gbps=gm.get("d2h_pageable_gbps"), vram_free_mib_with_context=gm.get("vram_free_mib_with_context"))
        rm = meas.get("ram") or {}
        if rm.get("read_gbps_max"):
            profile["memory"]["measured"] = {"read_gbps_max": rm["read_gbps_max"], "read_gbps_by_threads": rm["read_gbps_by_threads"], "method": rm.get("method")}
        # the all-core streaming figure from cpu_dot is the better estimate of what the bus can deliver to the CPU
        for r in (meas.get("cpu_dot") or {}).get("rows", []):
            if r.get("kind") == "ram" and r.get("set_label") == "all_cores":
                profile["memory"].setdefault("measured", {})["read_gbps_all_cores_stream"] = r.get("stream_gbps_equiv")
            if r.get("kind") == "ram" and r.get("set_label") == "p_cores":
                profile["memory"].setdefault("measured", {})["read_gbps_p_cores_stream"] = r.get("stream_gbps_equiv")
            if r.get("kind") == "l2":
                profile["cpu"].setdefault("measured", {})[f"int8_gops_{r.get('set_label')}"] = r.get("gops_total")
        zc = meas.get("igpu_zero_copy") or {}
        for g in gpus:
            if g.get("integrated") and isinstance(zc.get("alone"), list):
                for d in zc["alone"]:
                    if d.get("name") and g.get("name") and (d["name"] in g["name"] or g["name"] in d["name"]):
                        g.setdefault("measured", {}).update(host_ptr_zero_copy=d.get("map_returns_same_pointer"), host_ptr_read_gbps=d.get("host_ptr_read_gbps_median"),
                                                            host_ptr_int8_dot_gops=d.get("host_ptr_int8_dot_gops_median"), empty_kernel_roundtrip_us=d.get("empty_kernel_roundtrip_us_median"))
                for d in zc.get("with_cpu_ram_contention") or []:
                    if isinstance(d, dict) and d.get("name") and g.get("name") and (d["name"] in g["name"] or g["name"] in d["name"]):
                        g.setdefault("measured", {})["host_ptr_read_gbps_under_cpu_contention"] = d.get("host_ptr_read_gbps_median")
        ovm = meas.get("openvino") or {}
        for b in ovm.get("bench") or []:
            if b.get("tiny_infer") is None:  # the device failed (e.g. a non-Intel GPU seen through OpenVINO's OpenCL plugin)
                continue
            tgt = None
            if b.get("device", "").startswith("NPU"):
                tgt = next((n for n in npus if n.get("vendor") == "Intel"), None)
            elif b.get("device", "").startswith("GPU"):
                tgt = next((g for g in gpus if g.get("vendor") == "Intel"), None)
            if tgt is not None:
                best_const = [m for m in b.get("matmul_const", []) if "error" not in m and m.get("M") == 1]
                tgt.setdefault("measured", {}).update(
                    ov_tiny_graph_infer_us=(b.get("tiny_infer") or {}).get("median_us"),
                    ov_const_weight_matmul_m1_eff_gbps_max=max((m["eff_weight_gbps"] for m in best_const), default=None),
                    ov_param_weight_matmul_m1_eff_gbps_max=max((m["eff_weight_gbps"] for m in b.get("matmul_param", []) if "error" not in m and m.get("M") == 1), default=None),
                    ov_chain_eff_gbps_max=max((m["eff_weight_gbps"] for m in b.get("chain", []) if "error" not in m), default=None))
    profile["measurements"] = meas
    profile["log"] = log
    profile["duration_s"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(profile, f, indent=1, default=str)
        f.write("\n")
    # short human summary on stderr
    cpu = profile["cpu"]
    hy = cpu.get("hybrid", {})
    print(f"hwdetect: {cpu.get('model')} | {cpu.get('physical_cores')} cores ({len(hy.get('p_cores', []))}P+{len(hy.get('e_cores', []))}E), SMT {cpu.get('smt_active')} | "
          f"RAM {round((profile['memory'].get('total_bytes') or 0) / 2**30, 1)} GiB", file=sys.stderr)
    for g in gpus:
        r = g.get("reported", {})
        print(f"  GPU {g.get('vendor')} {g.get('name')} | SMs/EUs {r.get('sm_count') or r.get('eu_count')} | VRAM {round((r.get('vram_total_bytes') or 0) / 2**20)} MiB | "
              f"cc {r.get('compute_capability')} | access {g.get('access')}", file=sys.stderr)
    for n in npus:
        print(f"  NPU {n.get('vendor')} {n.get('name')} | driver {n.get('kernel_driver') or n.get('api')} | access {n.get('access')}", file=sys.stderr)
    print(f"  storage: {profile['storage'].get('fstype')} on {[d.get('model') for d in profile['storage'].get('physical_disks', [])]} encrypted={profile['storage'].get('encrypted')} "
          f"O_DIRECT={(profile['storage'].get('o_direct') or {}).get('supported')}", file=sys.stderr)
    print(f"  fingerprint {profile['fingerprint']} | measurements: {meas.get('mode')} | wrote {args.out} in {profile['duration_s']} s", file=sys.stderr)


if __name__ == "__main__":
    main()
