#pragma once

// Zero-copy allocator (tools/optimizer P2-T18). Compiled only with LLAMA_EXT_ZERO_COPY on Linux; OFF = upstream.
// A region is a page-aligned block of host memory that is either plain anonymous memory or a udmabuf (a memfd
// exported as a dma-buf through /dev/udmabuf), so another device can import it by file descriptor.
// Run-time switch: env LLAMA_EXT_ZERO_COPY = 0|1|auto (auto = off unless a tune table or preset enables it).
//
// udmabuf size limit: the kernel module refuses a region larger than its parameter
// /sys/module/udmabuf/parameters/size_limit_mb (64 MiB by default; EINVAL). create() names the limit in its error.
// Larger buffers need several regions or an administrator who raises the limit (decided in P2-T20).
// ptr() maps the backing memfd (same pages as the dma-buf), so O_DIRECT reads and cudaHostRegister see ordinary shmem.

#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include <cstddef>
#    include <cstdint>
#    include <string>

enum llama_zc_kind {
    LLAMA_ZC_ANON    = 0,  // anonymous mmap, fd() == -1
    LLAMA_ZC_UDMABUF = 1,  // memfd + UDMABUF_CREATE, fd() is the dma-buf
};

// system page size (sysconf)
size_t llama_zc_page_size();

// alignment of file offset, length and buffer address that O_DIRECT needs for this file: statx STATX_DIOALIGN when
// available, else the file system block size, never below 512; at least 1.
size_t llama_zc_direct_align(const std::string & path);

// true only when env LLAMA_EXT_ZERO_COPY is "1" (also "on", "true"); "0", "auto" or unset = false. The -lm zero-copy
// load mode (llama-zc-load.h) does not use it: there unset and auto honour the flag, and only 0 switches it off.
bool llama_zc_enabled();

// the udmabuf module's largest region in bytes (/sys/module/udmabuf/parameters/size_limit_mb, or the file at path),
// 0 when unknown
size_t llama_zc_udmabuf_limit(const char * path = nullptr);

// RAM that zero-copy regions may take, read at run time. Region pages are anonymous (or shmem): the kernel cannot drop
// them and read them again as it does a mapping's file pages, it can only swap them, so regions that do not fit end in
// an OOM kill during the fill, not in an error. bytes is the smallest of MemAvailable (<proc>/meminfo) and, for the
// process's cgroup v2 and each ancestor (<proc>/self/cgroup, <cgroup_root><path>), min(memory.high, memory.max)
// minus its unreclaimable usage (anon + shmem of memory.stat); limits of "max" are skipped.
struct llama_zc_ram_room {
    uint64_t    bytes = UINT64_MAX;  // UINT64_MAX: nothing could be read
    std::string source;              // what gave bytes: "MemAvailable" or "cgroup <path> memory.high|memory.max"
    std::string detail;              // every value read, for the log
};

// Limits: unreclaimable kernel memory charged to the cgroup (kernel stacks, page tables, unreclaimable slab, percpu,
// sockets) is not subtracted, so the room is overstated by that much (tens of MiB); the default reserve of 0 protects
// only the fill of the regions, not the KV cache and compute buffers allocated afterwards (LLAMA_EXT_ZC_RAM_RESERVE_MIB).
llama_zc_ram_room llama_zc_read_ram_room(const std::string & proc        = "/proc",
                                         const std::string & cgroup_root = "/sys/fs/cgroup");

// whether need bytes of regions fit: need + reserve <= room.bytes; true when the room is unknown
bool llama_zc_ram_fits(uint64_t need, const llama_zc_ram_room & room, uint64_t reserve);

class llama_zc_region {
  public:
    ~llama_zc_region();
    llama_zc_region(const llama_zc_region &)             = delete;
    llama_zc_region & operator=(const llama_zc_region &) = delete;

    // size is rounded up to a multiple of the page size. Returns nullptr and sets err on failure
    // (the errno text is included, e.g. when /dev/udmabuf cannot be opened).
    static llama_zc_region * create(size_t size, llama_zc_kind kind, std::string & err);

    // dma-buf fd to export (udmabuf), -1 for anonymous regions
    int fd() const { return fd_; }

    void * ptr() const { return ptr_; }

    size_t size() const { return size_; }

    llama_zc_kind kind() const { return kind_; }

    // Offset into a region at base such that base + offset and file_offset have the same misalignment modulo align
    // (align = llama_zc_direct_align(path)), so fill_from_file can read the aligned middle of a span that starts at
    // file_offset with O_DIRECT. The region must be at least span length + align bytes. Every later byte of the span
    // keeps the congruence, so a tensor at file offset t sits at base + offset + (t - file_offset).
    static size_t place(const void * base, uint64_t file_offset, size_t align);

    // Read len bytes of path starting at offset into the region (at region_off, default 0).
    // direct: O_DIRECT for the middle part. When file offset and destination address have the same misalignment
    // (e.g. a GGUF tensor at a 32-byte aligned offset), the head up to the next alignment boundary and the tail are
    // read buffered and the aligned middle with O_DIRECT (a caller places data so that region_off % align ==
    // offset % align); otherwise everything is buffered. Falls back to buffered
    // reads plus posix_fadvise(DONTNEED) when the file system returns EINVAL (e.g. tmpfs). *used_direct reports
    // whether O_DIRECT really served the middle part.
    bool fill_from_file(const std::string & path,
                        uint64_t            offset,
                        size_t              len,
                        bool                direct,
                        std::string &       err,
                        size_t              region_off  = 0,
                        bool *              used_direct = nullptr);

  private:
    llama_zc_region()    = default;
    int           fd_    = -1;  // dma-buf fd (udmabuf only)
    int           memfd_ = -1;  // backing memfd (udmabuf only)
    void *        ptr_   = nullptr;
    size_t        size_  = 0;
    llama_zc_kind kind_  = LLAMA_ZC_ANON;
};

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
