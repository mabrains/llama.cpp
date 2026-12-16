#pragma once

// Zero-copy allocator (tools/optimizer P2-T18). Compiled only with LLAMA_EXT_ZERO_COPY; OFF = upstream.
// A region is a page-aligned block of host memory that is either plain anonymous memory or a udmabuf (a memfd
// exported as a dma-buf through /dev/udmabuf), so another device can import it by file descriptor.
// Run-time switch: env LLAMA_EXT_ZERO_COPY = 0|1|auto (auto = off unless a tune table or preset enables it).

#ifdef LLAMA_EXT_ZERO_COPY

#    include <cstddef>
#    include <cstdint>
#    include <string>

enum llama_zc_kind {
    LLAMA_ZC_ANON    = 0,  // anonymous mmap, fd() == -1
    LLAMA_ZC_UDMABUF = 1,  // memfd + UDMABUF_CREATE, fd() is the dma-buf
};

constexpr size_t LLAMA_ZC_ALIGN = 4096;  // O_DIRECT offset, length and address alignment, also the page size

// true only when env LLAMA_EXT_ZERO_COPY is "1" (also "on", "true"); "0", "auto" or unset = false
bool llama_zc_enabled();

class llama_zc_region {
  public:
    ~llama_zc_region();
    llama_zc_region(const llama_zc_region &)             = delete;
    llama_zc_region & operator=(const llama_zc_region &) = delete;

    // size is rounded up to a multiple of LLAMA_ZC_ALIGN. Returns nullptr and sets err on failure
    // (the errno text is included, e.g. when /dev/udmabuf cannot be opened).
    static llama_zc_region * create(size_t size, llama_zc_kind kind, std::string & err);

    int fd() const { return fd_; }

    void * ptr() const { return ptr_; }

    size_t size() const { return size_; }

    llama_zc_kind kind() const { return kind_; }

    // Read len bytes of path starting at offset into the region (at region_off, default 0).
    // direct: use O_DIRECT for the aligned part; falls back to buffered reads plus posix_fadvise(DONTNEED) when the
    // file system returns EINVAL (e.g. tmpfs). Unaligned offsets and tails are read buffered. *used_direct reports
    // whether O_DIRECT really served the aligned part.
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

#endif  // LLAMA_EXT_ZERO_COPY
