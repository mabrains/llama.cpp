// tools/optimizer P2-T19: device legs of the zero-copy allocator test (built only with LLAMA_EXT_ZERO_COPY).
// `test-ext-zc-alloc --kind K` makes one region of kind K and writes a byte pattern from the CPU. Then the integrated
// GPU reads it (an OpenCL kernel on the dma-buf import, else a Level Zero import read by a GPU copy) and CUDA reads it
// (a kernel on the registered host memory, else a kernel on a staged copy when the mapping cannot be registered). The
// zero-copy paths read a second pattern through the same import or registration: the pages are shared, not copied.
// OpenCL, Level Zero and the CUDA driver are opened with dlopen: no headers or libraries are needed at build time.
// Output: one line "<device>: pattern ok (<how>)" per device that read the bytes, then
// "summary: kind=K cpu=ok igpu=zero-copy|n/a|skipped|failed cuda=zero-copy|staged|skipped|failed". A device whose
// runtime or hardware is missing fails the run unless env LLAMA_ZC_TEST_ALLOW_NO_DEVICE names it (comma list: npu,
// igpu, cuda, or all). CUDA must register anon and udmabuf regions (zero-copy); only npu_host may be staged.
// Every CPU write ends with llama_zc_region::sync_for_device: the iGPU's import does not snoop the CPU caches here, so
// without it the second generation is partly stale in the iGPU's view (P2-T19b).
#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)
#    include "../src/ext/llama-zc-alloc.h"
#    include "../src/ext/llama-zc-ze.h"

#    include <dirent.h>
#    include <dlfcn.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <algorithm>
#    include <atomic>
#    include <cerrno>
#    include <cstdint>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <memory>
#    include <string>
#    include <vector>

int  zc_device_legs(llama_zc_kind kind, size_t size);
bool zc_test_allow_missing(const char * what);
bool zc_test_skip_npu(std::string & why);

bool zc_test_allow_missing(const char * what) {
    const char * v = std::getenv("LLAMA_ZC_TEST_ALLOW_NO_DEVICE");
    if (!v) {
        return false;
    }
    const std::string s = std::string(",") + v + ",";
    return s.find(",all,") != std::string::npos || s.find(std::string(",") + what + ",") != std::string::npos;
}

// an npu_host region may be skipped only when LLAMA_ZC_TEST_ALLOW_NO_DEVICE names npu and the NPU or its runtime is
// missing; an allocation or export error on a machine that has one stays a failure
bool zc_test_skip_npu(std::string & why) {
    return zc_test_allow_missing("npu") && !llama_zc_npu_present(why);
}

// byte i of pattern generation gen; the OpenCL and PTX kernels compute the same formula
static uint8_t zc_pat(uint64_t i, uint32_t gen) {
    const uint32_t x = (uint32_t) i * 2654435761u + gen * 40503u;
    return (uint8_t) (x >> 24);
}

// the CPU writes generation gen into the whole region, then ends the write for the devices (sync_for_device: a
// dma-buf importer that does not snoop the CPU caches reads memory, not the CPU's dirty lines); the error, or ""
static std::string zc_write(llama_zc_region & r, uint32_t gen) {
    uint8_t * b = (uint8_t *) r.ptr();
    for (size_t i = 0; i < r.size(); i++) {
        b[i] = zc_pat(i, gen);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);  // also drains write-combining buffers
    std::string err;
    return r.sync_for_device(0, r.size(), err) ? std::string() : "sync_for_device after the CPU write: " + err;
}

static size_t zc_mismatches(const void * p, size_t n, uint32_t gen) {
    const uint8_t * b   = (const uint8_t *) p;
    size_t          bad = 0;
    for (size_t i = 0; i < n; i++) {
        bad += b[i] != zc_pat(i, gen);
    }
    return bad;
}

struct zc_leg {
    bool         ok      = false;
    bool         missing = false;  // the runtime or the hardware is not there
    bool         wrong   = false;  // the device read the memory and saw other bytes (never masked by a fallback)
    std::string  how;              // ok: how the device read the bytes; otherwise why not
    const char * mode = "ok";      // ok: "zero-copy" (read the region's own pages) or "staged" (read a copy)
};

template <typename T> static bool zc_dlsym(void * lib, const char * name, T & fn) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    return fn != nullptr;
}

static std::string zc_kb(const char * file, const char * key) {
    FILE * f = std::fopen(file, "r");
    if (!f) {
        return "?";
    }
    std::string  v  = "?";
    const size_t kl = std::strlen(key);
    char         line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long long x = 0;
        if (!std::strncmp(line, key, kl) && line[kl] == ':' && std::sscanf(line + kl + 1, "%lld", &x) == 1) {
            v = std::to_string(x);
            break;
        }
    }
    std::fclose(f);
    return v;
}

// Process and system memory in kB, then the memory lines of the fdinfo of every DRM and accel fd. A driver mapping
// (npu_host) is in neither VmRSS nor RssShmem; the system Shmem and the drivers' fdinfo show where its pages are.
static void zc_print_memory(const char * when) {
    std::printf("memory %s: VmRSS=%s kB RssShmem=%s kB system Shmem=%s kB\n", when,
                zc_kb("/proc/self/status", "VmRSS").c_str(), zc_kb("/proc/self/status", "RssShmem").c_str(),
                zc_kb("/proc/meminfo", "Shmem").c_str());
    DIR * d = opendir("/proc/self/fd");
    if (!d) {
        return;
    }
    while (dirent * e = readdir(d)) {
        char path[320];
        char target[256];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%s", e->d_name);
        const ssize_t n = readlink(path, target, sizeof(target) - 1);
        if (n <= 0) {
            continue;
        }
        target[n] = 0;
        if (std::strncmp(target, "/dev/dri/", 9) != 0 && std::strncmp(target, "/dev/accel/", 11) != 0) {
            continue;
        }
        std::snprintf(path, sizeof(path), "/proc/self/fdinfo/%s", e->d_name);
        FILE * f = std::fopen(path, "r");
        if (!f) {
            continue;
        }
        std::string out;
        char        line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "drm-driver:", 11) && std::strncmp(line, "drm-total-", 10) &&
                std::strncmp(line, "drm-resident-", 13) && std::strncmp(line, "drm-shared-", 11)) {
                continue;
            }
            line[std::strcspn(line, "\n")] = 0;
            std::replace(line, line + std::strlen(line), '\t', ' ');
            out += (out.empty() ? "" : "; ") + std::string(line);
        }
        std::fclose(f);
        if (!out.empty()) {
            std::printf("memory %s: fd %s (%s): %s\n", when, e->d_name, target, out.c_str());
        }
    }
    closedir(d);
}

// ---- integrated GPU through OpenCL: import the dma-buf (cl_khr_external_memory), read it with a kernel ----

namespace zc_cl {
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef void *   handle;

constexpr cl_ulong DEVICE_TYPE_GPU                                = 1u << 2;
constexpr cl_uint  DEVICE_NAME                                    = 0x102B;
constexpr cl_uint  DEVICE_HOST_UNIFIED_MEMORY                     = 0x1035;
constexpr cl_uint  DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR = 0x204F;
constexpr cl_uint  PROGRAM_BUILD_LOG                              = 0x1183;
constexpr cl_ulong MEM_READ_WRITE                                 = 1u << 0;
constexpr cl_ulong MEM_READ_ONLY                                  = 1u << 2;
constexpr cl_ulong MEM_COPY_HOST_PTR                              = 1u << 5;
constexpr cl_uint  EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR             = 0x2067;

struct api {
    cl_int (*GetPlatformIDs)(cl_uint, handle *, cl_uint *);
    cl_int (*GetDeviceIDs)(handle, cl_ulong, cl_uint, handle *, cl_uint *);
    cl_int (*GetDeviceInfo)(handle, cl_uint, size_t, void *, size_t *);
    handle (*CreateContext)(const intptr_t *,
                            cl_uint,
                            const handle *,
                            void (*)(const char *, const void *, size_t, void *),
                            void *,
                            cl_int *);
    handle (*CreateCommandQueue)(handle, handle, cl_ulong, cl_int *);
    handle (*CreateBufferWithProperties)(handle, const cl_ulong *, cl_ulong, size_t, void *, cl_int *);
    handle (*CreateBuffer)(handle, cl_ulong, size_t, void *, cl_int *);
    handle (*CreateProgramWithSource)(handle, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(handle, cl_uint, const handle *, const char *, void (*)(handle, void *), void *);
    cl_int (*GetProgramBuildInfo)(handle, handle, cl_uint, size_t, void *, size_t *);
    handle (*CreateKernel)(handle, const char *, cl_int *);
    cl_int (*SetKernelArg)(handle, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(handle,
                                   handle,
                                   cl_uint,
                                   const size_t *,
                                   const size_t *,
                                   const size_t *,
                                   cl_uint,
                                   const handle *,
                                   handle *);
    cl_int (*EnqueueRead)(handle, handle, cl_uint, size_t, size_t, void *, cl_uint, const handle *, handle *);
    cl_int (*EnqueueWrite)(handle, handle, cl_uint, size_t, size_t, const void *, cl_uint, const handle *, handle *);
    cl_int (*Finish)(handle);
    cl_int (*ReleaseMemObject)(handle);
    cl_int (*ReleaseKernel)(handle);
    cl_int (*ReleaseProgram)(handle);
    cl_int (*ReleaseCommandQueue)(handle);
    cl_int (*ReleaseContext)(handle);
};

// counts the bytes of buf[0, n) that differ from pattern generation gen (the formula of zc_pat)
static const char * kernel_src =
    "__kernel void zc_check(__global const uchar * buf, ulong n, uint gen, __global uint * bad) {\n"
    "    for (ulong i = get_global_id(0); i < n; i += get_global_size(0)) {\n"
    "        uint x = (uint) i * 2654435761u + gen * 40503u;\n"
    "        if (buf[i] != (uchar) (x >> 24)) {\n"
    "            atomic_inc(bad);\n"
    "        }\n"
    "    }\n"
    "}\n";

// the loaded entry points, or nullptr and why not
static const api * load(std::string & why) {
    static api         t;
    static std::string err;
    static const bool  ok = [] {
        void * lib = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            err = "no libOpenCL.so.1";
            return false;
        }
        const char * missing = nullptr;
        auto         need    = [&](const char * name, auto & fn) {
            if (!zc_dlsym(lib, name, fn) && !missing) {
                missing = name;
            }
        };
        need("clGetPlatformIDs", t.GetPlatformIDs);
        need("clGetDeviceIDs", t.GetDeviceIDs);
        need("clGetDeviceInfo", t.GetDeviceInfo);
        need("clCreateContext", t.CreateContext);
        need("clCreateCommandQueue", t.CreateCommandQueue);
        need("clCreateBufferWithProperties", t.CreateBufferWithProperties);
        need("clCreateBuffer", t.CreateBuffer);
        need("clCreateProgramWithSource", t.CreateProgramWithSource);
        need("clBuildProgram", t.BuildProgram);
        need("clGetProgramBuildInfo", t.GetProgramBuildInfo);
        need("clCreateKernel", t.CreateKernel);
        need("clSetKernelArg", t.SetKernelArg);
        need("clEnqueueNDRangeKernel", t.EnqueueNDRangeKernel);
        need("clEnqueueReadBuffer", t.EnqueueRead);
        need("clEnqueueWriteBuffer", t.EnqueueWrite);
        need("clFinish", t.Finish);
        need("clReleaseMemObject", t.ReleaseMemObject);
        need("clReleaseKernel", t.ReleaseKernel);
        need("clReleaseProgram", t.ReleaseProgram);
        need("clReleaseCommandQueue", t.ReleaseCommandQueue);
        need("clReleaseContext", t.ReleaseContext);
        if (missing) {
            err = std::string("libOpenCL.so.1 has no ") + missing;
            return false;
        }
        return true;
    }();
    if (!ok) {
        why = err;
        return nullptr;
    }
    return &t;
}

struct objs {
    const api * cl    = nullptr;
    handle      ctx   = nullptr;
    handle      queue = nullptr;
    handle      prog  = nullptr;
    handle      kern  = nullptr;
    handle      bad   = nullptr;
    handle      mem   = nullptr;

    ~objs() {
        if (mem) {
            cl->ReleaseMemObject(mem);
        }
        if (bad) {
            cl->ReleaseMemObject(bad);
        }
        if (kern) {
            cl->ReleaseKernel(kern);
        }
        if (prog) {
            cl->ReleaseProgram(prog);
        }
        if (queue) {
            cl->ReleaseCommandQueue(queue);
        }
        if (ctx) {
            cl->ReleaseContext(ctx);
        }
    }
};
}  // namespace zc_cl

static zc_leg zc_igpu_opencl(llama_zc_region & r, uint32_t & gen) {
    using namespace zc_cl;
    zc_leg      leg;
    const api * cl = load(leg.how);
    if (!cl) {
        leg.missing = true;
        return leg;
    }
    cl_uint np = 0;
    if (cl->GetPlatformIDs(0, nullptr, &np) != 0 || np == 0) {
        leg.missing = true;
        leg.how     = "no OpenCL platform";
        return leg;
    }
    std::vector<handle> plats(np);
    cl->GetPlatformIDs(np, plats.data(), nullptr);
    handle dev = nullptr;
    for (handle p : plats) {
        cl_uint nd = 0;
        if (cl->GetDeviceIDs(p, DEVICE_TYPE_GPU, 0, nullptr, &nd) != 0 || nd == 0) {
            continue;
        }
        std::vector<handle> devs(nd);
        cl->GetDeviceIDs(p, DEVICE_TYPE_GPU, nd, devs.data(), nullptr);
        for (handle d : devs) {
            cl_uint unified = 0;  // the integrated GPU shares host memory
            if (cl->GetDeviceInfo(d, DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr) == 0 && unified) {
                dev = d;
                break;
            }
        }
        if (dev) {
            break;
        }
    }
    if (!dev) {
        leg.missing = true;
        leg.how     = "no integrated GPU among the OpenCL devices";
        return leg;
    }
    char name[256] = "?";
    cl->GetDeviceInfo(dev, DEVICE_NAME, sizeof(name) - 1, name, nullptr);
    name[sizeof(name) - 1] = 0;
    cl_uint types[16];
    size_t  tsz        = 0;
    bool    advertised = false;  // informational: the import is tried either way
    if (cl->GetDeviceInfo(dev, DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR, sizeof(types), types, &tsz) == 0) {
        for (size_t i = 0; i < tsz / sizeof(cl_uint) && i < 16; i++) {
            advertised = advertised || types[i] == EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR;
        }
    }
    objs   o;
    cl_int e = 0;
    o.cl     = cl;
    o.ctx    = cl->CreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
    if (!o.ctx) {
        leg.how = "clCreateContext: " + std::to_string(e);
        return leg;
    }
    o.queue = cl->CreateCommandQueue(o.ctx, dev, 0, &e);
    if (!o.queue) {
        leg.how = "clCreateCommandQueue: " + std::to_string(e);
        return leg;
    }
    const char * src = kernel_src;
    const size_t len = std::strlen(src);
    o.prog           = cl->CreateProgramWithSource(o.ctx, 1, &src, &len, &e);
    if (!o.prog) {
        leg.how = "clCreateProgramWithSource: " + std::to_string(e);
        return leg;
    }
    e = cl->BuildProgram(o.prog, 1, &dev, "-cl-std=CL1.2", nullptr, nullptr);
    if (e != 0) {
        char   log[1024] = "";
        size_t n         = 0;
        cl->GetProgramBuildInfo(o.prog, dev, PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &n);
        log[std::min(n, sizeof(log) - 1)] = 0;
        leg.how                           = "clBuildProgram: " + std::to_string(e) + ": " + log;
        return leg;
    }
    o.kern = cl->CreateKernel(o.prog, "zc_check", &e);
    if (!o.kern) {
        leg.how = "clCreateKernel: " + std::to_string(e);
        return leg;
    }
    cl_uint zero = 0;
    o.bad        = cl->CreateBuffer(o.ctx, MEM_READ_WRITE | MEM_COPY_HOST_PTR, sizeof(zero), &zero, &e);
    if (!o.bad) {
        leg.how = "clCreateBuffer: " + std::to_string(e);
        return leg;
    }
    const int      fd      = dup(r.fd());  // an importer may keep the fd: a dup that is never closed after a success
    const cl_ulong props[] = { EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR, (cl_ulong) fd, 0 };
    o.mem                  = cl->CreateBufferWithProperties(o.ctx, props, MEM_READ_ONLY, r.size(), nullptr, &e);
    if (!o.mem) {
        close(fd);
        leg.how = std::string("dma-buf import (") + (advertised ? "advertised" : "not advertised") +
                  " by the device) failed: " + std::to_string(e);
        return leg;
    }
    for (int round = 0; round < 2; round++) {
        if (round == 1) {
            leg.how = zc_write(r, ++gen);  // a second generation through the same import
            if (!leg.how.empty()) {
                return leg;
            }
        }
        const cl_ulong n   = r.size();
        const cl_uint  g   = gen;
        const size_t   gws = n < (1u << 20) ? (size_t) n : (size_t) (1u << 20);
        cl_uint        bad = 0;
        e                  = cl->EnqueueWrite(o.queue, o.bad, 1, 0, sizeof(zero), &zero, 0, nullptr, nullptr);
        e                  = e ? e : cl->SetKernelArg(o.kern, 0, sizeof(handle), &o.mem);
        e                  = e ? e : cl->SetKernelArg(o.kern, 1, sizeof(n), &n);
        e                  = e ? e : cl->SetKernelArg(o.kern, 2, sizeof(g), &g);
        e                  = e ? e : cl->SetKernelArg(o.kern, 3, sizeof(handle), &o.bad);
        e = e ? e : cl->EnqueueNDRangeKernel(o.queue, o.kern, 1, nullptr, &gws, nullptr, 0, nullptr, nullptr);
        e = e ? e : cl->EnqueueRead(o.queue, o.bad, 1, 0, sizeof(bad), &bad, 0, nullptr, nullptr);
        e = e ? e : cl->Finish(o.queue);
        if (e != 0) {
            leg.how = "OpenCL kernel on the import: error " + std::to_string(e);
            return leg;
        }
        if (bad != 0) {
            leg.wrong = true;
            leg.how = "OpenCL kernel on the dma-buf import saw " + std::to_string(bad) + " wrong bytes of generation " +
                      std::to_string(gen);
            return leg;
        }
    }
    leg.ok   = true;
    leg.mode = "zero-copy";
    leg.how  = std::string("OpenCL kernel on the dma-buf import, 2 generations through one import, ") + name;
    return leg;
}

// ---- integrated GPU through Level Zero: import the dma-buf as a device allocation, read it with a GPU copy ----

struct zc_ze_objs {
    const zc_ze::api * ze   = nullptr;
    zc_ze::handle      ctx  = nullptr;
    zc_ze::handle      list = nullptr;
    void *             imp  = nullptr;

    ~zc_ze_objs() {
        if (list) {
            ze->CommandListDestroy(list);
        }
        if (imp) {
            ze->MemFree(ctx, imp);
        }
        if (ctx) {
            ze->ContextDestroy(ctx);
        }
    }
};

static std::string zc_ze_err(const char * what, zc_ze::result rc) {
    char b[96];
    std::snprintf(b, sizeof(b), "%s: 0x%x", what, (unsigned) rc);
    return b;
}

static zc_leg zc_igpu_level_zero(llama_zc_region & r, uint32_t & gen) {
    zc_leg             leg;
    const zc_ze::api * ze = zc_ze::get(leg.how);
    if (!ze) {
        leg.missing = true;
        return leg;
    }
    zc_ze::handle            drv = nullptr, dev = nullptr;
    zc_ze::device_properties props;
    if (!zc_ze::find_device(*ze, zc_ze::DEVICE_TYPE_GPU, zc_ze::DEVICE_PROPERTY_FLAG_INTEGRATED, drv, dev, &props)) {
        leg.missing = true;
        leg.how     = "no integrated GPU among the Level Zero devices";
        return leg;
    }
    props.name[sizeof(props.name) - 1] = 0;
    zc_ze_objs          o;
    zc_ze::context_desc cd = { zc_ze::STYPE_CONTEXT_DESC, nullptr, 0 };
    o.ze                   = ze;
    zc_ze::result rc       = ze->ContextCreate(drv, &cd, &o.ctx);
    if (rc != 0) {
        o.ctx   = nullptr;
        leg.how = zc_ze_err("zeContextCreate on the integrated GPU", rc);
        return leg;
    }
    const int                        fd = dup(r.fd());  // as for OpenCL: never closed after a successful import
    zc_ze::external_memory_import_fd im = { zc_ze::STYPE_EXTERNAL_MEMORY_IMPORT_FD, nullptr,
                                            zc_ze::EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, fd };
    zc_ze::device_mem_alloc_desc     dd = { zc_ze::STYPE_DEVICE_MEM_ALLOC_DESC, &im, 0, 0 };
    rc                                  = ze->MemAllocDevice(o.ctx, &dd, r.size(), llama_zc_page_size(), dev, &o.imp);
    if (rc != 0 || !o.imp) {
        o.imp = nullptr;
        close(fd);
        leg.how = zc_ze_err("zeMemAllocDevice importing the dma-buf", rc);
        return leg;
    }
    zc_ze::command_queue_desc qd = { zc_ze::STYPE_COMMAND_QUEUE_DESC,       nullptr, 0, 0, 0,
                                     zc_ze::COMMAND_QUEUE_MODE_SYNCHRONOUS, 0 };
    rc                           = ze->CommandListCreateImmediate(o.ctx, dev, &qd, &o.list);
    if (rc != 0) {
        o.list  = nullptr;
        leg.how = zc_ze_err("zeCommandListCreateImmediate", rc);
        return leg;
    }
    std::vector<uint8_t> host(r.size());
    for (int round = 0; round < 2; round++) {
        if (round == 1) {
            leg.how = zc_write(r, ++gen);  // a second generation through the same import
            if (!leg.how.empty()) {
                return leg;
            }
        }
        std::memset(host.data(), 0, host.size());
        rc = ze->CommandListAppendMemoryCopy(o.list, host.data(), o.imp, r.size(), nullptr, 0, nullptr);
        if (rc == 0 && ze->CommandListHostSynchronize) {
            rc = ze->CommandListHostSynchronize(o.list, UINT64_MAX);
        }
        if (rc != 0) {
            leg.how = zc_ze_err("GPU copy from the import", rc);
            return leg;
        }
        const size_t bad = zc_mismatches(host.data(), host.size(), gen);
        if (bad != 0) {
            leg.wrong = true;
            leg.how   = "GPU copy from the Level Zero import gave " + std::to_string(bad) +
                      " wrong bytes of generation " + std::to_string(gen);
            return leg;
        }
    }
    leg.ok   = true;
    leg.mode = "zero-copy";
    leg.how  = std::string("Level Zero import read by a GPU copy, 2 generations through one import, ") + props.name;
    return leg;
}

// ---- CUDA: register the host memory and read it with a kernel; a staged copy when registration is refused ----

namespace zc_cu {
typedef int                CUresult;
typedef int                CUdevice;
typedef void *             handle;
typedef unsigned long long devptr;

constexpr unsigned HOST_REGISTER_PORTABLE          = 0x01;
constexpr unsigned HOST_REGISTER_DEVICEMAP         = 0x02;
constexpr int      JIT_ERROR_LOG_BUFFER            = 5;  // CUjit_option
constexpr int      JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;

struct api {
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGetCount)(int *);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*DeviceGetName)(char *, int, CUdevice);
    CUresult (*DevicePrimaryCtxRetain)(handle *, CUdevice);
    CUresult (*DevicePrimaryCtxRelease)(CUdevice);
    CUresult (*CtxSetCurrent)(handle);
    CUresult (*CtxSynchronize)();
    CUresult (*MemAlloc)(devptr *, size_t);
    CUresult (*MemFree)(devptr);
    CUresult (*MemsetD32)(devptr, unsigned, size_t);
    CUresult (*MemcpyHtoD)(devptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, devptr, size_t);
    CUresult (*MemHostRegister)(void *, size_t, unsigned);
    CUresult (*MemHostUnregister)(void *);
    CUresult (*MemHostGetDevicePointer)(devptr *, void *, unsigned);
    CUresult (*MemAllocHost)(void **, size_t);
    CUresult (*MemFreeHost)(void *);
    CUresult (*ModuleLoadDataEx)(handle *, const void *, unsigned, int *, void **);
    CUresult (*ModuleGetFunction)(handle *, handle, const char *);
    CUresult (*ModuleUnload)(handle);
    CUresult (*LaunchKernel)(handle,
                             unsigned,
                             unsigned,
                             unsigned,
                             unsigned,
                             unsigned,
                             unsigned,
                             unsigned,
                             handle,
                             void **,
                             void **);
    CUresult (*GetErrorString)(CUresult, const char **);
};

// counts the bytes of buf[0, n) that differ from pattern generation gen (the formula of zc_pat); the driver
// compiles it for the device at load time
static const char * ptx = R"PTX(
.version 6.0
.target sm_50
.address_size 64

.visible .entry zc_check(
    .param .u64 zc_buf,
    .param .u64 zc_n,
    .param .u32 zc_gen,
    .param .u64 zc_bad
)
{
    .reg .pred  %p<3>;
    .reg .b32   %r<12>;
    .reg .b64   %rd<8>;

    ld.param.u64        %rd1, [zc_buf];
    ld.param.u64        %rd2, [zc_n];
    ld.param.u32        %r1, [zc_gen];
    ld.param.u64        %rd3, [zc_bad];
    cvta.to.global.u64  %rd1, %rd1;
    cvta.to.global.u64  %rd3, %rd3;
    mov.u32             %r2, %ctaid.x;
    mov.u32             %r3, %ntid.x;
    mov.u32             %r4, %tid.x;
    mov.u32             %r5, %nctaid.x;
    mul.wide.u32        %rd4, %r2, %r3;
    cvt.u64.u32         %rd5, %r4;
    add.u64             %rd4, %rd4, %rd5;
    mul.wide.u32        %rd6, %r5, %r3;
    mul.lo.u32          %r6, %r1, 40503;
ZC_LOOP:
    setp.ge.u64         %p1, %rd4, %rd2;
    @%p1 bra            ZC_DONE;
    add.u64             %rd7, %rd1, %rd4;
    ld.global.u8        %r7, [%rd7];
    cvt.u32.u64         %r8, %rd4;
    mad.lo.u32          %r9, %r8, 0x9E3779B1, %r6;
    shr.u32             %r10, %r9, 24;
    setp.eq.u32         %p2, %r7, %r10;
    @%p2 bra            ZC_NEXT;
    red.global.add.u32  [%rd3], 1;
ZC_NEXT:
    add.u64             %rd4, %rd4, %rd6;
    bra.uni             ZC_LOOP;
ZC_DONE:
    ret;
}
)PTX";

static const api * load(std::string & why) {
    static api         t;
    static std::string err;
    static const bool  ok = [] {
        void * lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            err = "no libcuda.so.1";
            return false;
        }
        const char * missing = nullptr;
        auto         need    = [&](const char * name, auto & fn) {
            if (!zc_dlsym(lib, name, fn) && !missing) {
                missing = name;
            }
        };
        need("cuInit", t.Init);
        need("cuDeviceGetCount", t.DeviceGetCount);
        need("cuDeviceGet", t.DeviceGet);
        need("cuDeviceGetName", t.DeviceGetName);
        need("cuDevicePrimaryCtxRetain", t.DevicePrimaryCtxRetain);
        if (!zc_dlsym(lib, "cuDevicePrimaryCtxRelease_v2", t.DevicePrimaryCtxRelease)) {
            need("cuDevicePrimaryCtxRelease", t.DevicePrimaryCtxRelease);
        }
        need("cuCtxSetCurrent", t.CtxSetCurrent);
        need("cuCtxSynchronize", t.CtxSynchronize);
        need("cuMemAlloc_v2", t.MemAlloc);
        need("cuMemFree_v2", t.MemFree);
        need("cuMemsetD32_v2", t.MemsetD32);
        need("cuMemcpyHtoD_v2", t.MemcpyHtoD);
        need("cuMemcpyDtoH_v2", t.MemcpyDtoH);
        need("cuMemHostRegister_v2", t.MemHostRegister);
        need("cuMemHostUnregister", t.MemHostUnregister);
        need("cuMemHostGetDevicePointer_v2", t.MemHostGetDevicePointer);
        need("cuMemAllocHost_v2", t.MemAllocHost);
        need("cuMemFreeHost", t.MemFreeHost);
        need("cuModuleLoadDataEx", t.ModuleLoadDataEx);
        need("cuModuleGetFunction", t.ModuleGetFunction);
        need("cuModuleUnload", t.ModuleUnload);
        need("cuLaunchKernel", t.LaunchKernel);
        need("cuGetErrorString", t.GetErrorString);
        if (missing) {
            err = std::string("libcuda.so.1 has no ") + missing;
            return false;
        }
        return true;
    }();
    if (!ok) {
        why = err;
        return nullptr;
    }
    return &t;
}

struct objs {
    const api * cu     = nullptr;
    CUdevice    dev    = 0;
    bool        retain = false;
    handle      mod    = nullptr;
    devptr      bad    = 0;
    devptr      buf    = 0;
    void *      reg    = nullptr;  // registered host range
    void *      pinned = nullptr;  // bounce buffer of the staged path

    ~objs() {
        if (reg) {
            cu->MemHostUnregister(reg);
        }
        if (pinned) {
            cu->MemFreeHost(pinned);
        }
        if (buf) {
            cu->MemFree(buf);
        }
        if (bad) {
            cu->MemFree(bad);
        }
        if (mod) {
            cu->ModuleUnload(mod);
        }
        if (retain) {
            cu->DevicePrimaryCtxRelease(dev);
        }
    }
};
}  // namespace zc_cu

static zc_leg zc_cuda(llama_zc_region & r, uint32_t & gen) {
    using namespace zc_cu;
    zc_leg      leg;
    const api * cu = load(leg.how);
    if (!cu) {
        leg.missing = true;
        return leg;
    }
    auto err = [&](const char * what, CUresult rc) {
        const char * s = nullptr;
        cu->GetErrorString(rc, &s);
        return std::string(what) + ": " + (s ? s : "error " + std::to_string(rc));
    };
    int ndev = 0;
    if (cu->Init(0) != 0 || cu->DeviceGetCount(&ndev) != 0 || ndev == 0) {
        leg.missing = true;
        leg.how     = "no CUDA device";
        return leg;
    }
    objs o;
    o.cu               = cu;
    CUresult rc        = cu->DeviceGet(&o.dev, 0);
    char     name[128] = "?";
    if (rc == 0) {
        cu->DeviceGetName(name, (int) sizeof(name), o.dev);
    }
    handle ctx = nullptr;
    rc         = rc ? rc : cu->DevicePrimaryCtxRetain(&ctx, o.dev);
    o.retain   = rc == 0;
    rc         = rc ? rc : cu->CtxSetCurrent(ctx);
    if (rc != 0) {
        leg.how = err("CUDA context", rc);
        return leg;
    }
    char   log[2048] = "";
    int    opts[2]   = { JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void * vals[2]   = { log, (void *) (uintptr_t) sizeof(log) };
    rc               = cu->ModuleLoadDataEx(&o.mod, ptx, 2, opts, vals);
    if (rc != 0) {
        o.mod   = nullptr;
        leg.how = err("loading the PTX kernel", rc) + " " + log;
        return leg;
    }
    handle fn = nullptr;
    rc        = cu->ModuleGetFunction(&fn, o.mod, "zc_check");
    rc        = rc ? rc : cu->MemAlloc(&o.bad, sizeof(unsigned));
    if (rc != 0) {
        leg.how = err("kernel setup", rc);
        return leg;
    }
    // count the bytes of buf that differ from generation g
    auto check = [&](devptr buf, uint32_t g, unsigned & bad) {
        devptr             b      = buf;
        devptr             cnt    = o.bad;
        unsigned long long n      = r.size();
        unsigned           gg     = g;
        void *             args[] = { &b, &n, &gg, &cnt };
        const unsigned     blocks = (unsigned) std::min<unsigned long long>((n + 255) / 256, 4096);
        CUresult           e      = cu->MemsetD32(o.bad, 0, 1);
        e                         = e ? e : cu->LaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr);
        e                         = e ? e : cu->CtxSynchronize();
        e                         = e ? e : cu->MemcpyDtoH(&bad, o.bad, sizeof(bad));
        return e;
    };
    unsigned bad = 0;
    rc           = cu->MemHostRegister(r.ptr(), r.size(), HOST_REGISTER_PORTABLE | HOST_REGISTER_DEVICEMAP);
    if (rc == 0) {
        o.reg         = r.ptr();
        devptr mapped = 0;
        rc            = cu->MemHostGetDevicePointer(&mapped, r.ptr(), 0);
        for (int round = 0; rc == 0 && round < 2; round++) {
            if (round == 1) {
                leg.how = zc_write(r, ++gen);  // a second generation through the same registration
                if (!leg.how.empty()) {
                    return leg;
                }
            }
            rc = check(mapped, gen, bad);
            if (rc == 0 && bad != 0) {
                leg.wrong = true;
                leg.how   = "kernel on the registered host memory saw " + std::to_string(bad) +
                          " wrong bytes of generation " + std::to_string(gen);
                return leg;
            }
        }
        if (rc != 0) {
            leg.how = err("kernel on the registered host memory", rc);
            return leg;
        }
        leg.ok   = true;
        leg.mode = "zero-copy";
        leg.how  = std::string("zero-copy: kernel on the registered host memory, 2 generations through one ") +
                  "registration, " + name;
        return leg;
    }
    // registration refused
    const std::string refused = err("cuMemHostRegister refused the mapping", rc);
    if (r.kind() != LLAMA_ZC_NPU_HOST) {
        // anon and udmabuf map ordinary pages: they are the kinds that give CUDA zero-copy, so a refusal fails
        leg.how =
            refused + " (an " + llama_zc_kind_name(r.kind()) + " region must register: it is a CUDA zero-copy kind)";
        return leg;
    }
    // npu_host (SPK-P2-02: the NPU driver's mapping cannot be registered): read a staged copy in device memory
    if (r.host_pinnable()) {
        std::printf("NOTE cuda: /proc/self/smaps showed ordinary pages, yet %s\n", refused.c_str());
    }
    rc = cu->MemAlloc(&o.buf, r.size());
    if (rc != 0) {
        leg.how = refused + "; " + err("device buffer for the staged copy", rc);
        return leg;
    }
    const char * via = "pageable copy";
    if (cu->MemcpyHtoD(o.buf, r.ptr(), r.size()) != 0) {
        via                = "pinned bounce buffer";
        const size_t chunk = 8u << 20;
        rc                 = cu->MemAllocHost(&o.pinned, chunk);
        for (size_t off = 0; rc == 0 && off < r.size(); off += chunk) {
            const size_t n = std::min(chunk, r.size() - off);
            std::memcpy(o.pinned, (const uint8_t *) r.ptr() + off, n);
            rc = cu->MemcpyHtoD(o.buf + off, o.pinned, n);
        }
        if (rc != 0) {
            leg.how = refused + "; " + err("staged copy", rc);
            return leg;
        }
    }
    rc = check(o.buf, gen, bad);
    if (rc != 0) {
        leg.how = refused + "; " + err("kernel on the staged copy", rc);
        return leg;
    }
    if (bad != 0) {
        leg.wrong = true;
        leg.how   = "kernel on the staged copy saw " + std::to_string(bad) + " wrong bytes";
        return leg;
    }
    leg.ok   = true;
    leg.mode = "staged";
    leg.how  = std::string("staged copy (") + via + "), not zero-copy: " + refused +
              ", host_pinnable=" + std::to_string((int) r.host_pinnable()) + ", " + name;
    return leg;
}

int zc_device_legs(llama_zc_kind kind, size_t size) {
    const char * kname  = llama_zc_kind_name(kind);
    int          fails  = 0;
    // one line per device; returns the device's word for the summary line
    auto         report = [&](const char * dev, const zc_leg & leg) -> const char * {
        if (leg.ok) {
            std::printf("%s: pattern ok (%s)\n", dev, leg.how.c_str());
            return leg.mode;
        }
        if (leg.missing && !leg.wrong && zc_test_allow_missing(dev)) {
            std::printf("SKIP %s: %s (LLAMA_ZC_TEST_ALLOW_NO_DEVICE)\n", dev, leg.how.c_str());
            return "skipped";
        }
        std::fprintf(stderr, "FAIL %s: %s%s\n", dev, leg.how.c_str(),
                     leg.missing ? " (LLAMA_ZC_TEST_ALLOW_NO_DEVICE can skip a missing device)" : "");
        fails++;
        return "failed";
    };
    std::string                      err;
    std::unique_ptr<llama_zc_region> r(llama_zc_region::create(size, kind, err));
    if (!r) {
        std::string why;
        if (kind == LLAMA_ZC_NPU_HOST && zc_test_skip_npu(why)) {
            std::printf("SKIP devices: %s (LLAMA_ZC_TEST_ALLOW_NO_DEVICE names npu)\n", why.c_str());
            return 0;
        }
        std::fprintf(stderr, "FAIL devices: no %s region of %zu bytes: %s\n", kname, size, err.c_str());
        return 1;
    }
    std::printf("devices: %s region of %zu bytes, fd=%s, host_pinnable=%d\n", kname, r->size(),
                r->fd() >= 0 ? "yes" : "no", (int) r->host_pinnable());
    uint32_t          gen       = 1;
    const char *      cpu_word  = "failed";
    const char *      igpu_word = "failed";
    const std::string werr      = zc_write(*r, gen);
    if (!werr.empty()) {
        std::fprintf(stderr, "FAIL devices: %s\n", werr.c_str());
        return 1;
    }
    zc_print_memory("after the CPU write");
    {
        // the CPU: the region's mapping, and the dma-buf mapped again when the exporter allows it
        zc_leg      cpu;
        size_t      bad = zc_mismatches(r->ptr(), r->size(), gen);
        std::string how = "ptr()";
        if (bad == 0 && r->fd() >= 0) {
            void * m = mmap(nullptr, r->size(), PROT_READ, MAP_SHARED, r->fd(), 0);
            if (m == MAP_FAILED) {
                how += "; mmap of the dma-buf refused: " + std::string(std::strerror(errno));
            } else {
                bad = zc_mismatches(m, r->size(), gen);
                munmap(m, r->size());
                how += " and the dma-buf mapped again";
            }
        }
        cpu.ok    = bad == 0;
        cpu.wrong = bad != 0;
        cpu.how   = bad ? std::to_string(bad) + " wrong bytes of generation " + std::to_string(gen) : how;
        cpu_word  = report("cpu", cpu);
    }
    if (r->fd() < 0) {
        std::printf("igpu: not applicable (an %s region has no dma-buf to import)\n", kname);
        igpu_word = "n/a";
    } else {
        zc_leg leg = zc_igpu_opencl(*r, gen);
        if (!leg.ok && !leg.wrong) {
            std::printf("NOTE igpu: OpenCL path not used (%s); trying Level Zero\n", leg.how.c_str());
            zc_leg l0 = zc_igpu_level_zero(*r, gen);
            if (!l0.ok && !l0.wrong) {
                l0.missing = leg.missing && l0.missing;
                l0.how     = "OpenCL: " + leg.how + "; Level Zero: " + l0.how;
            }
            leg = l0;
        }
        igpu_word = report("igpu", leg);
        zc_print_memory("after the iGPU legs");
    }
    const char * cuda_word = report("cuda", zc_cuda(*r, gen));
    zc_print_memory("after the CUDA leg");
    // one line for the record: igpu and cuda say zero-copy (the device read the region's own pages), staged (a copy),
    // n/a, skipped or failed
    std::printf("summary: kind=%s cpu=%s igpu=%s cuda=%s\n", kname, cpu_word, igpu_word, cuda_word);
    return fails;
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
