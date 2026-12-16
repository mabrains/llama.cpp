#ifdef LLAMA_EXT_ZERO_COPY

#    include "llama-zc-alloc.h"

#    include <fcntl.h>
#    include <linux/udmabuf.h>
#    include <sys/ioctl.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <cerrno>
#    include <cstdlib>
#    include <cstring>
#    include <memory>

static std::string zc_errno(const char * what) {
    return std::string(what) + ": " + std::strerror(errno);
}

bool llama_zc_enabled() {
    const char * v = std::getenv("LLAMA_EXT_ZERO_COPY");
    if (!v) {
        return false;
    }
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true");
}

llama_zc_region::~llama_zc_region() {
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

llama_zc_region * llama_zc_region::create(size_t size, llama_zc_kind kind, std::string & err) {
    if (size == 0) {
        err = "size is 0";
        return nullptr;
    }
    size = (size + LLAMA_ZC_ALIGN - 1) & ~(LLAMA_ZC_ALIGN - 1);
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
        errno = e;
        err   = zc_errno("UDMABUF_CREATE");
        return nullptr;
    }
    r->fd_   = dfd;
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
    if (p == MAP_FAILED) {
        err = zc_errno("mmap dma-buf");
        return nullptr;
    }
    r->ptr_ = p;
    return r.release();
}

// read exactly len bytes at offset into dst; false on error or short file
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
            *err_no = 0;  // end of file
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
    char * dst         = (char *) ptr_ + region_off;
    // aligned part: offset and the destination address must be multiples of the alignment
    size_t aligned_len = 0;
    if (direct && offset % LLAMA_ZC_ALIGN == 0 && region_off % LLAMA_ZC_ALIGN == 0) {
        aligned_len = len & ~(LLAMA_ZC_ALIGN - 1);
    }
    int bfd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (bfd < 0) {
        err = zc_errno("open");
        return false;
    }
    size_t done = 0;
    bool   ok   = true;
    int    eno  = 0;
    if (aligned_len) {
        int dfd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd >= 0) {
            const size_t chunk     = 8u << 20;
            bool         direct_ok = true;
            // O_DIRECT cannot pin the pages of a dma-buf mapping (EFAULT): then read into an aligned bounce buffer
            // (still O_DIRECT, still no page cache) and copy
            void *       bounce    = nullptr;
            while (done < aligned_len) {
                size_t n  = aligned_len - done < chunk ? aligned_len - done : chunk;
                char * to = bounce ? (char *) bounce : dst + done;
                if (!zc_pread_all(dfd, to, n, offset + done, &eno)) {
                    if (eno == EFAULT && !bounce && kind_ == LLAMA_ZC_UDMABUF &&
                        posix_memalign(&bounce, LLAMA_ZC_ALIGN, chunk) == 0) {
                        eno = 0;
                        continue;
                    }
                    if (eno == EINVAL) {
                        direct_ok = false;  // file system refuses O_DIRECT reads: buffered for the rest
                        break;
                    }
                    ok = false;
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
            // other errors (e.g. EACCES) would fail the buffered open too; EINVAL (tmpfs, FUSE) falls back
            eno = errno;
            ok  = false;
        }
    }
    if (ok && done < len) {
        size_t from = done;
        if (zc_pread_all(bfd, dst + from, len - from, offset + from, &eno)) {
            if (direct) {
                posix_fadvise(bfd, (off_t) (offset + from), (off_t) (len - from), POSIX_FADV_DONTNEED);
            }
        } else {
            ok = false;
        }
    }
    close(bfd);
    if (!ok) {
        err = eno ? (std::string("read: ") + std::strerror(eno)) : std::string("read: file is shorter than requested");
        return false;
    }
    return true;
}

#endif  // LLAMA_EXT_ZERO_COPY
