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

// true only when env LLAMA_EXT_ZERO_COPY is "1" (also "on", "true"); "0", "auto" or unset = false
bool llama_zc_enabled();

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
