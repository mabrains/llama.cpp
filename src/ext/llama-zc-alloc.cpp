#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)

#    include "llama-zc-alloc.h"

#    include <fcntl.h>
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
    return true;
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
