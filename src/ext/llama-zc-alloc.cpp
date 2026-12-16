#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include "llama-zc-alloc.h"

#    include "llama-zc-ze.h"

#    include <dlfcn.h>
#    include <fcntl.h>
#    include <linux/dma-buf.h>
#    include <linux/udmabuf.h>
#    include <sys/ioctl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>

#    include <cerrno>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <memory>
#    include <mutex>
#    include <vector>

#    if defined(__x86_64__) || defined(__i386__)
#        include <cpuid.h>
#        include <immintrin.h>
#    endif

static std::string zc_errno(const char * what) {
    return std::string(what) + ": " + std::strerror(errno);
}

size_t llama_zc_page_size() {
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t) p : 4096;
}

size_t llama_zc_direct_align(const std::string & path) {
#    ifdef STATX_DIOALIGN
    struct statx sx;
    if (statx(AT_FDCWD, path.c_str(), 0, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
        sx.stx_dio_offset_align > 0) {
        size_t a = sx.stx_dio_offset_align;
        if (sx.stx_dio_mem_align > a) {
            a = sx.stx_dio_mem_align;
        }
        return a;
    }
#    endif
    struct stat st;
    size_t      a = 512;
    if (stat(path.c_str(), &st) == 0 && st.st_blksize > (long) a) {
        a = (size_t) st.st_blksize;
    }
    return a;
}

bool llama_zc_enabled() {
    const char * v = std::getenv("LLAMA_EXT_ZERO_COPY");
    if (!v) {
        return false;
    }
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true");
}

const char * llama_zc_kind_name(llama_zc_kind kind) {
    switch (kind) {
        case LLAMA_ZC_ANON:
            return "anon";
        case LLAMA_ZC_UDMABUF:
            return "udmabuf";
        case LLAMA_ZC_NPU_HOST:
            return "npu_host";
    }
    return "unknown";
}

bool llama_zc_kind_from_str(const std::string & s, llama_zc_kind & kind) {
    for (llama_zc_kind k : llama_zc_kind_order) {
        if (s == llama_zc_kind_name(k)) {
            kind = k;
            return true;
        }
    }
    return false;
}

llama_zc_region::~llama_zc_region() {
    if (kind_ == LLAMA_ZC_NPU_HOST) {
        release_npu_host();  // frees the allocation in the NPU's context and sets ptr_ = nullptr; fd_ is closed below
    }
    if (ptr_) {
        munmap(ptr_, size_);
    }
    if (fd_ >= 0) {
        close(fd_);
    }
    if (memfd_ >= 0) {
        close(memfd_);
    }
}

static long zc_udmabuf_limit_mb(const char * path = nullptr) {
    FILE * f = std::fopen(path ? path : "/sys/module/udmabuf/parameters/size_limit_mb", "r");
    if (!f) {
        return -1;
    }
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) {
        v = -1;
    }
    std::fclose(f);
    return v;
}

size_t llama_zc_udmabuf_limit(const char * path) {
    const long mb = zc_udmabuf_limit_mb(path);
    return mb > 0 ? (size_t) mb * 1024 * 1024 : 0;
}

static bool zc_read_text(const std::string & path, std::string & out) {
    FILE * f = std::fopen(path.c_str(), "r");
    if (!f) {
        return false;
    }
    out.clear();
    char   buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return true;
}

// the number after "key" at the start of a line ("key: 123 kB" in meminfo, "key 123" in memory.stat)
static bool zc_line_value(const std::string & text, const char * key, uint64_t & v) {
    const size_t klen = std::strlen(key);
    for (size_t pos = 0; pos < text.size();) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) {
            eol = text.size();
        }
        if (text.compare(pos, klen, key) == 0 && pos + klen < eol &&
            (text[pos + klen] == ':' || text[pos + klen] == ' ')) {
            const char * s             = text.c_str() + pos + klen + 1;
            char *       end           = nullptr;
            errno                      = 0;
            const unsigned long long x = std::strtoull(s, &end, 10);
            if (end == s || errno != 0) {
                return false;
            }
            v = x;
            return true;
        }
        pos = eol + 1;
    }
    return false;
}

// a cgroup v2 limit file: false when missing, unreadable or "max"
static bool zc_cgroup_limit(const std::string & path, uint64_t & v) {
    std::string s;
    if (!zc_read_text(path, s) || s.compare(0, 3, "max") == 0) {
        return false;
    }
    char * end                 = nullptr;
    errno                      = 0;
    const unsigned long long x = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || errno != 0) {
        return false;
    }
    v = x;
    return true;
}

static std::string zc_mib(uint64_t b) {
    return std::to_string(b >> 20) + " MiB";
}

llama_zc_ram_room llama_zc_read_ram_room(const std::string & proc, const std::string & cgroup_root) {
    llama_zc_ram_room room;
    std::string       text;
    uint64_t          v = 0;
    if (zc_read_text(proc + "/meminfo", text) && zc_line_value(text, "MemAvailable", v)) {
        room.bytes  = v * 1024;
        room.source = "MemAvailable";
        room.detail = "MemAvailable " + zc_mib(room.bytes);
    }

    // cgroup v2: the "0::<path>" line of /proc/self/cgroup
    std::string cg;
    if (zc_read_text(proc + "/self/cgroup", text)) {
        for (size_t pos = 0; pos < text.size();) {
            size_t eol = text.find('\n', pos);
            if (eol == std::string::npos) {
                eol = text.size();
            }
            if (text.compare(pos, 3, "0::") == 0) {
                cg = text.substr(pos + 3, eol - pos - 3);
                break;
            }
            pos = eol + 1;
        }
    }
    // every level from the process's cgroup up to "/" (inside a cgroup namespace the process's own level is "/", and
    // its limit files sit at the cgroup root; on a host the real root has no limit files and is skipped)
    for (std::string p = cg; !p.empty();) {
        const std::string level = p;
        const std::string dir   = cgroup_root + (p == "/" ? "" : p);
        if (p == "/") {
            p.clear();
        } else {
            const size_t sl = p.rfind('/');
            p               = sl == 0 ? "/" : p.substr(0, sl);
        }
        uint64_t     lim   = UINT64_MAX;
        uint64_t     x     = 0;
        const char * which = nullptr;
        if (zc_cgroup_limit(dir + "/memory.max", x) && x < lim) {
            lim   = x;
            which = "memory.max";
        }
        if (zc_cgroup_limit(dir + "/memory.high", x) && x <= lim) {
            lim   = x;
            which = "memory.high";
        }
        if (!which) {
            continue;
        }
        uint64_t anon  = 0;
        uint64_t shmem = 0;
        if (zc_read_text(dir + "/memory.stat", text)) {
            zc_line_value(text, "anon", anon);
            zc_line_value(text, "shmem", shmem);
        }
        const uint64_t used = anon + shmem;
        const uint64_t r    = lim > used ? lim - used : 0;
        room.detail += std::string(room.detail.empty() ? "" : "; ") + "cgroup " + level + " " + which + " " +
                       zc_mib(lim) + " - anon+shmem " + zc_mib(used) + " = " + zc_mib(r);
        if (r < room.bytes) {
            room.bytes  = r;
            room.source = "cgroup " + level + " " + which;
        }
    }
    return room;
}

bool llama_zc_ram_fits(uint64_t need, const llama_zc_ram_room & room, uint64_t reserve) {
    if (room.bytes == UINT64_MAX) {
        return true;
    }
    return need <= room.bytes && reserve <= room.bytes - need;
}

size_t llama_zc_region::place(const void * base, uint64_t file_offset, size_t align) {
    if (align <= 1) {
        return 0;
    }
    const size_t want = (size_t) (file_offset % align);
    const size_t have = (size_t) ((uintptr_t) base % align);
    return (want + align - have) % align;
}

llama_zc_region * llama_zc_region::create(size_t size, llama_zc_kind kind, std::string & err) {
    if (size == 0) {
        err = "size is 0";
        return nullptr;
    }
    const size_t page = llama_zc_page_size();
    size              = (size + page - 1) / page * page;
    if (kind == LLAMA_ZC_NPU_HOST) {
        return create_npu_host(size, err);  // end of this file
    }
    std::unique_ptr<llama_zc_region> r(new llama_zc_region());
    r->size_ = size;
    r->kind_ = kind;
    if (kind == LLAMA_ZC_ANON) {
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            err = zc_errno("mmap anonymous");
            return nullptr;
        }
        r->ptr_ = p;
        return r.release();
    }
    if (kind != LLAMA_ZC_UDMABUF) {
        err = "unknown kind";
        return nullptr;
    }
    int dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (dev < 0) {
        err = zc_errno("open /dev/udmabuf");
        return nullptr;
    }
    r->memfd_ = memfd_create("llama-zc", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (r->memfd_ < 0) {
        err = zc_errno("memfd_create");
        close(dev);
        return nullptr;
    }
    if (ftruncate(r->memfd_, (off_t) size) < 0 || fcntl(r->memfd_, F_ADD_SEALS, F_SEAL_SHRINK) < 0) {
        err = zc_errno("memfd ftruncate/seal");
        close(dev);
        return nullptr;
    }
    struct udmabuf_create c;
    std::memset(&c, 0, sizeof(c));
    c.memfd  = (__u32) r->memfd_;
    c.flags  = UDMABUF_FLAGS_CLOEXEC;
    c.offset = 0;
    c.size   = size;
    int dfd  = ioctl(dev, UDMABUF_CREATE, &c);
    int e    = errno;
    close(dev);
    if (dfd < 0) {
        errno    = e;
        err      = zc_errno("UDMABUF_CREATE");
        long lim = zc_udmabuf_limit_mb();
        if (lim >= 0 && size > (size_t) lim * 1024 * 1024) {
            err += " (region of " + std::to_string(size >> 20) +
                   " MiB exceeds the udmabuf module's size_limit_mb=" + std::to_string(lim) + ")";
        }
        return nullptr;
    }
    r->fd_   = dfd;
    // map the memfd, not the dma-buf: same pages, but ordinary shmem (O_DIRECT and cudaHostRegister work on it)
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, r->memfd_, 0);
    if (p == MAP_FAILED) {
        err = zc_errno("mmap memfd");
        return nullptr;
    }
    r->ptr_ = p;
    return r.release();
}

// read exactly len bytes at offset into dst; false on error or short file (*err_no 0 = end of file)
static bool zc_pread_all(int fd, char * dst, size_t len, uint64_t off, int * err_no) {
    while (len) {
        ssize_t n = pread(fd, dst, len, (off_t) off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            *err_no = errno;
            return false;
        }
        if (n == 0) {
            *err_no = 0;
            return false;
        }
        dst += n;
        off += (uint64_t) n;
        len -= (size_t) n;
    }
    return true;
}

bool llama_zc_region::fill_from_file(const std::string & path,
                                     uint64_t            offset,
                                     size_t              len,
                                     bool                direct,
                                     std::string &       err,
                                     size_t              region_off,
                                     bool *              used_direct) {
    if (used_direct) {
        *used_direct = false;
    }
    if (region_off > size_ || len > size_ - region_off) {
        err = "range does not fit the region";
        return false;
    }
    char * dst  = (char *) ptr_ + region_off;
    // head [0, head) buffered, middle [head, head + mid) O_DIRECT, tail buffered. O_DIRECT needs file offset, length
    // and address aligned, so the offset and the address must have the same misalignment.
    size_t head = 0, mid = 0;
    if (direct && len) {
        const size_t a = llama_zc_direct_align(path);
        if (a > 0 && offset % a == (uintptr_t) dst % a) {
            head = (size_t) ((a - offset % a) % a);
            if (head < len) {
                mid = (len - head) / a * a;
            }
        }
    }
    int bfd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (bfd < 0) {
        err = zc_errno("open");
        return false;
    }
    bool ok       = true;
    int  eno      = 0;
    // buffered read of file bytes [from, to) relative to the start of the request
    auto buffered = [&](size_t from, size_t to) {
        if (to > from) {
            if (!zc_pread_all(bfd, dst + from, to - from, offset + from, &eno)) {
                return false;
            }
            if (direct) {
                posix_fadvise(bfd, (off_t) (offset + from), (off_t) (to - from), POSIX_FADV_DONTNEED);
            }
        }
        return true;
    };
    size_t done = 0;  // bytes of the request that are in place
    if (mid) {
        ok = buffered(0, head);
        if (ok) {
            done    = head;
            int dfd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (dfd >= 0) {
                const size_t chunk     = 8u << 20;
                const size_t end       = head + mid;
                bool         direct_ok = true;
                // if O_DIRECT cannot pin the pages (EFAULT), read into an aligned bounce buffer and copy
                void *       bounce    = nullptr;
                while (done < end) {
                    size_t n  = end - done < chunk ? end - done : chunk;
                    char * to = bounce ? (char *) bounce : dst + done;
                    if (!zc_pread_all(dfd, to, n, offset + done, &eno)) {
                        if (eno == EFAULT && !bounce && posix_memalign(&bounce, llama_zc_page_size(), chunk) == 0) {
                            eno = 0;
                            continue;
                        }
                        if (eno == EINVAL) {
                            direct_ok = false;  // file system refuses O_DIRECT reads: buffered for the rest
                        } else {
                            ok = false;
                        }
                        break;
                    }
                    if (bounce) {
                        std::memcpy(dst + done, bounce, n);
                    }
                    done += n;
                }
                std::free(bounce);
                close(dfd);
                if (used_direct && direct_ok && ok) {
                    *used_direct = true;
                }
            } else if (errno != EINVAL) {
                eno = errno;
                ok  = false;
            }
        }
    }
    if (ok) {
        ok = buffered(done, len);
    }
    close(bfd);
    if (!ok) {
        err = eno ? (std::string("read: ") + std::strerror(eno)) : std::string("read: file is shorter than requested");
        return false;
    }
    // the buffered parts and the bounce copies are CPU writes: make them visible to non-snooping dma-buf importers
    return sync_for_device(region_off, len, err);
}

#    if defined(__x86_64__) || defined(__i386__)
__attribute__((target("clflushopt"))) static void zc_clflushopt(const char * p, const char * end, size_t line) {
    for (; p < end; p += line) {
        _mm_clflushopt(const_cast<char *>(p));
    }
}

// write the cache lines of [ptr, ptr + n) back to memory: clflushopt when the CPU has it (CPUID.(7,0):EBX bit 23),
// else clflush; the line size is CPUID.1:EBX[15:8] * 8 bytes
static void zc_write_back(const void * ptr, size_t n) {
    static const size_t line = [] {
        unsigned     a = 0, b = 0, c = 0, d = 0;
        const size_t l = __get_cpuid(1, &a, &b, &c, &d) ? ((b >> 8) & 0xff) * 8 : 0;
        return l ? l : (size_t) 64;
    }();
    static const bool opt = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 23));
    }();
    const char * p   = (const char *) ptr - (uintptr_t) ptr % line;
    const char * end = (const char *) ptr + n;
    if (opt) {
        zc_clflushopt(p, end, line);
    } else {
        for (; p < end; p += line) {
            _mm_clflush(p);
        }
    }
    _mm_sfence();  // clflushopt is ordered only by fences
}
#    endif

bool llama_zc_region::sync_for_device(size_t off, size_t len, std::string & err) const {
    if (off > size_ || len > size_ - off) {
        err = "range does not fit the region";
        return false;
    }
    if (fd_ < 0 || len == 0) {
        return true;  // no dma-buf: no importer that could miss the CPU's cache lines
    }
#    if defined(__x86_64__) || defined(__i386__)
    zc_write_back((const char *) ptr_ + off, len);
#    endif
    // START then END, both WRITE: exporters that track the access need the pair (udmabuf builds its table at START and
    // refuses an END without one, EINVAL). START waits for the devices' fences; the lines are already written back, so
    // it cannot drop the CPU's bytes. END does the exporter's cache maintenance, if it has any.
    const uint64_t steps[2] = { DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE };
    for (const uint64_t flags : steps) {
        struct dma_buf_sync s;
        s.flags = flags;
        while (ioctl(fd_, DMA_BUF_IOCTL_SYNC, &s) < 0) {
            if (errno != EINTR && errno != EAGAIN) {
                err = zc_errno((flags & DMA_BUF_SYNC_END) ? "DMA_BUF_IOCTL_SYNC END|WRITE" :
                                                            "DMA_BUF_IOCTL_SYNC START|WRITE");
                return false;
            }
        }
    }
    return true;
}

// ---- npu_host (P2-T19): a Level Zero host allocation in the NPU's context, exported as a dma-buf. ptr() is the
// driver's CPU mapping, fd() the exported dma-buf that other devices import. Level Zero is opened with dlopen
// (llama-zc-ze.h), so neither its headers nor its library are needed at build time.

static std::string zc_hex(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%llx", (unsigned long long) v);
    return b;
}

namespace zc_ze {

template <typename T> static bool zc_sym(void * lib, const char * name, T & fn) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    return fn != nullptr;
}

const api * get(std::string & err) {
    static api         table;
    static std::string load_err;
    static const bool  ok = [] {
        void * lib = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char * e = dlerror();
            load_err       = std::string("dlopen libze_loader.so.1: ") + (e ? e : "unknown error");
            return false;
        }
        const char * missing = nullptr;
        auto         need    = [&](const char * name, auto & fn) {
            if (!zc_sym(lib, name, fn) && !missing) {
                missing = name;
            }
        };
        need("zeDeviceGet", table.DeviceGet);
        need("zeDeviceGetProperties", table.DeviceGetProperties);
        need("zeDeviceGetExternalMemoryProperties", table.DeviceGetExternalMemoryProperties);
        need("zeContextCreate", table.ContextCreate);
        need("zeContextDestroy", table.ContextDestroy);
        need("zeMemAllocHost", table.MemAllocHost);
        need("zeMemAllocDevice", table.MemAllocDevice);
        need("zeMemFree", table.MemFree);
        need("zeMemGetAllocProperties", table.MemGetAllocProperties);
        need("zeCommandListCreateImmediate", table.CommandListCreateImmediate);
        need("zeCommandListAppendMemoryCopy", table.CommandListAppendMemoryCopy);
        need("zeCommandListDestroy", table.CommandListDestroy);
        if (missing) {
            load_err = std::string("libze_loader.so.1 has no ") + missing;
            return false;
        }
        zc_sym(lib, "zeCommandListHostSynchronize", table.CommandListHostSynchronize);  // optional
        if (zc_sym(lib, "zeInitDrivers", table.InitDrivers)) {
            uint32_t              n  = 0;
            init_driver_type_desc d  = { STYPE_INIT_DRIVER_TYPE_DESC, nullptr,
                                         INIT_DRIVER_TYPE_FLAG_GPU | INIT_DRIVER_TYPE_FLAG_NPU };
            const result          rc = table.InitDrivers(&n, nullptr, &d);
            if (rc != 0) {
                load_err = "zeInitDrivers(GPU | NPU): " + zc_hex((uint32_t) rc);
                return false;
            }
            return true;  // the library stays loaded for the life of the process
        }
        if (!zc_sym(lib, "zeInit", table.Init) || !zc_sym(lib, "zeDriverGet", table.DriverGet)) {
            load_err = "libze_loader.so.1 has neither zeInitDrivers nor zeInit and zeDriverGet";
            return false;
        }
        const result rc = table.Init(0);
        if (rc != 0) {
            load_err = "zeInit(0): " + zc_hex((uint32_t) rc);
            return false;
        }
        return true;
    }();
    if (!ok) {
        err = load_err;
        return nullptr;
    }
    return &table;
}

// the GPU and NPU driver handles, through the same entry point that initialised them
static bool zc_drivers(const api & ze, std::vector<handle> & out) {
    init_driver_type_desc d    = { STYPE_INIT_DRIVER_TYPE_DESC, nullptr,
                                   INIT_DRIVER_TYPE_FLAG_GPU | INIT_DRIVER_TYPE_FLAG_NPU };
    auto                  list = [&](uint32_t * n, handle * h) {
        return ze.InitDrivers ? ze.InitDrivers(n, h, &d) : ze.DriverGet(n, h);
    };
    uint32_t n = 0;
    if (list(&n, nullptr) != 0 || n == 0) {
        return false;
    }
    out.resize(n);
    if (list(&n, out.data()) != 0) {
        return false;
    }
    out.resize(n);
    return true;
}

bool find_device(const api &         ze,
                 uint32_t            type,
                 uint32_t            flags,
                 handle &            driver,
                 handle &            device,
                 device_properties * props) {
    std::vector<handle> drivers;
    if (!zc_drivers(ze, drivers)) {
        return false;
    }
    const uint32_t nd = (uint32_t) drivers.size();
    for (uint32_t i = 0; i < nd; i++) {
        uint32_t n = 0;
        if (ze.DeviceGet(drivers[i], &n, nullptr) != 0 || n == 0) {
            continue;
        }
        std::vector<handle> devs(n);
        if (ze.DeviceGet(drivers[i], &n, devs.data()) != 0) {
            continue;
        }
        for (uint32_t j = 0; j < n; j++) {
            device_properties p;
            std::memset(&p, 0, sizeof(p));
            p.stype = STYPE_DEVICE_PROPERTIES;
            if (ze.DeviceGetProperties(devs[j], &p) != 0 || p.type != type || (p.flags & flags) != flags) {
                continue;
            }
            driver = drivers[i];
            device = devs[j];
            if (props) {
                *props = p;
            }
            return true;
        }
    }
    return false;
}

}  // namespace zc_ze

// One Level Zero context on the NPU, shared by all npu_host regions and reference-counted: created with the first
// region, destroyed with the last. Heap-allocated and never freed, so a region destroyed during exit still finds it.
struct zc_npu_state {
    std::mutex    mu;
    zc_ze::handle driver      = nullptr;
    zc_ze::handle device      = nullptr;
    zc_ze::handle ctx         = nullptr;
    uint64_t      max_alloc   = 0;           // the device's maxMemAllocSize
    int           refs        = 0;
    int           pinnable[2] = { -1, -1 };  // host_pinnable of this context's mappings, by caching flag; -1 = unknown
};

static zc_npu_state & zc_npu() {
    static zc_npu_state * s = new zc_npu_state();
    return *s;
}

static bool zc_npu_acquire(const zc_ze::api *& ze, zc_ze::handle & ctx, uint64_t & max_alloc, std::string & err) {
    ze = zc_ze::get(err);
    if (!ze) {
        return false;
    }
    zc_npu_state &              s = zc_npu();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.refs == 0) {
        zc_ze::device_properties props;
        if (!zc_ze::find_device(*ze, zc_ze::DEVICE_TYPE_VPU, 0, s.driver, s.device, &props)) {
            err = "no NPU (a Level Zero device of type VPU)";
            return false;
        }
        zc_ze::device_external_memory_properties em;
        std::memset(&em, 0, sizeof(em));
        em.stype = zc_ze::STYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES;
        // a driver without the query still gets the allocation attempt; one that answers must list dma-buf export
        if (ze->DeviceGetExternalMemoryProperties(s.device, &em) == 0 &&
            !(em.memoryAllocationExportTypes & zc_ze::EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)) {
            err = "the NPU driver does not export allocations as dma-buf (export types " +
                  zc_hex(em.memoryAllocationExportTypes) + ")";
            return false;
        }
        zc_ze::context_desc cd = { zc_ze::STYPE_CONTEXT_DESC, nullptr, 0 };
        const zc_ze::result rc = ze->ContextCreate(s.driver, &cd, &s.ctx);
        if (rc != 0) {
            s.ctx = nullptr;
            err   = "zeContextCreate on the NPU: " + zc_hex((uint32_t) rc);
            return false;
        }
        s.max_alloc = props.maxMemAllocSize;
    }
    s.refs++;
    ctx       = s.ctx;
    max_alloc = s.max_alloc;
    return true;
}

static void zc_npu_drop() {
    std::string                 err;
    const zc_ze::api *          ze = zc_ze::get(err);
    zc_npu_state &              s  = zc_npu();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.refs > 0 && --s.refs == 0) {
        if (ze && s.ctx) {
            ze->ContextDestroy(s.ctx);
        }
        s.ctx         = nullptr;
        s.pinnable[0] = s.pinnable[1] = -1;
    }
}

// Whether every mapping of [p, p + n) holds ordinary pages that get_user_pages can pin (O_DIRECT, cudaHostRegister):
// false when /proc/self/smaps shows VmFlags pf (VM_PFNMAP) or io (VM_IO) for a part of it, or a part is not mapped.
// Unknown (no smaps) counts as pinnable: the consumers still check their own calls.
static bool zc_range_pinnable(const void * p, size_t n) {
    FILE * f = std::fopen("/proc/self/smaps", "r");
    if (!f) {
        return true;
    }
    const uintptr_t lo = (uintptr_t) p, hi = lo + n;
    uintptr_t       covered  = lo;  // the vmas are listed in address order
    bool            in       = false;
    bool            pinnable = true;
    char            line[1024];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long a = 0, b = 0;
        char          perms[8];
        if (std::sscanf(line, "%lx-%lx %7s", &a, &b, perms) == 3 && std::strlen(perms) == 4) {
            in = a < hi && b > lo;
            if (in) {
                if (a > covered) {
                    pinnable = false;  // a hole in the range
                }
                if (b > covered) {
                    covered = b;
                }
            }
            continue;
        }
        if (in && std::strncmp(line, "VmFlags:", 8) == 0) {
            char * save = nullptr;
            for (char * t = strtok_r(line + 8, " \n", &save); t; t = strtok_r(nullptr, " \n", &save)) {
                if (!std::strcmp(t, "pf") || !std::strcmp(t, "io")) {
                    pinnable = false;
                }
            }
        }
    }
    std::fclose(f);
    return pinnable && covered >= hi;
}

// host_pinnable of an npu_host mapping: the mapping type is the driver's choice for the allocation flags, the same for
// every allocation of one context, so smaps (which walks every vma of the process) is read once per context and flags
static bool zc_npu_pinnable(const void * p, size_t n, bool cached) {
    zc_npu_state &              s = zc_npu();
    std::lock_guard<std::mutex> lock(s.mu);
    int &                       v = s.pinnable[cached ? 1 : 0];
    if (v < 0) {
        v = zc_range_pinnable(p, n) ? 1 : 0;
    }
    return v == 1;
}

bool llama_zc_npu_present(std::string & why) {
    const zc_ze::api * ze = zc_ze::get(why);
    if (!ze) {
        return false;
    }
    zc_ze::handle driver = nullptr, device = nullptr;
    if (!zc_ze::find_device(*ze, zc_ze::DEVICE_TYPE_VPU, 0, driver, device, nullptr)) {
        why = "no NPU (a Level Zero device of type VPU)";
        return false;
    }
    return true;
}

llama_zc_region * llama_zc_region::create_npu_host(size_t size, std::string & err) {
    const zc_ze::api * ze        = nullptr;
    zc_ze::handle      ctx       = nullptr;
    uint64_t           max_alloc = 0;
    if (!zc_npu_acquire(ze, ctx, max_alloc, err)) {
        err = "npu_host: " + err;
        return nullptr;
    }
    std::unique_ptr<llama_zc_region> r(new llama_zc_region());
    r->size_   = size;
    r->kind_   = LLAMA_ZC_NPU_HOST;
    r->ze_ctx_ = ctx;  // from here on the destructor frees the allocation and drops the context reference
    if (max_alloc && size > max_alloc) {
        err = "npu_host: region of " + std::to_string(size) + " bytes exceeds the NPU's maxMemAllocSize " +
              std::to_string(max_alloc);
        return nullptr;
    }
    zc_ze::external_memory_export_desc ex = { zc_ze::STYPE_EXTERNAL_MEMORY_EXPORT_DESC, nullptr,
                                              zc_ze::EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF };
    zc_ze::host_mem_alloc_desc hd = { zc_ze::STYPE_HOST_MEM_ALLOC_DESC, &ex, zc_ze::HOST_MEM_ALLOC_FLAG_BIAS_CACHED };
    void *                     p  = nullptr;
    zc_ze::result              rc = ze->MemAllocHost(ctx, &hd, size, llama_zc_page_size(), &p);
    if (rc != 0) {
        hd.flags = 0;  // a driver that refuses the caching hint picks its own
        p        = nullptr;
        rc       = ze->MemAllocHost(ctx, &hd, size, llama_zc_page_size(), &p);
    }
    if (rc != 0 || !p) {
        err = "npu_host: zeMemAllocHost with a dma-buf export descriptor (" + std::to_string(size) +
              " bytes): " + zc_hex((uint32_t) rc);
        return nullptr;
    }
    r->ptr_                                 = p;
    zc_ze::external_memory_export_fd    efd = { zc_ze::STYPE_EXTERNAL_MEMORY_EXPORT_FD, nullptr,
                                                zc_ze::EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF, -1 };
    zc_ze::memory_allocation_properties mp;
    std::memset(&mp, 0, sizeof(mp));
    mp.stype = zc_ze::STYPE_MEMORY_ALLOCATION_PROPERTIES;
    mp.pNext = &efd;
    rc       = ze->MemGetAllocProperties(ctx, p, &mp, nullptr);
    if (rc != 0 || efd.fd < 0) {
        err = "npu_host: zeMemGetAllocProperties gave no dma-buf fd: " + zc_hex((uint32_t) rc);
        return nullptr;
    }
    r->fd_ = efd.fd;  // owned by the region, closed by the destructor
    // the driver exports without DRM_CLOEXEC: until this fcntl, a fork + exec in another thread can inherit the fd
    if (fcntl(r->fd_, F_SETFD, FD_CLOEXEC) < 0) {
        err = "npu_host: " + zc_errno("fcntl(FD_CLOEXEC) on the exported dma-buf");
        return nullptr;
    }
    r->pinnable_ = zc_npu_pinnable(p, size, hd.flags != 0);
    return r.release();
}

void llama_zc_region::release_npu_host() {
    if (!ze_ctx_) {
        return;
    }
    if (ptr_) {
        std::string        err;
        const zc_ze::api * ze = zc_ze::get(err);
        if (ze) {
            ze->MemFree(ze_ctx_, ptr_);
        }
        ptr_ = nullptr;  // freed by the driver, not munmap
    }
    ze_ctx_ = nullptr;
    zc_npu_drop();
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
