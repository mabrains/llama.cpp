// tools/optimizer P2-T18: zero-copy allocator test (built only with LLAMA_EXT_ZERO_COPY)
// usage: test-ext-zc-alloc [dir] [--kind anon|udmabuf|npu_host] [--size MiB (default: udmabuf size_limit_mb, <= 256)]
//   no --kind (the ctest run): the anon and udmabuf allocator checks, CPU only
//   --kind K (P2-T19): the allocator checks of K, then the device legs on one region of K (test-ext-zc-devices.cpp)
#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)
#    include "../src/ext/llama-zc-alloc.h"

#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <cerrno>
#    include <cstdint>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <memory>
#    include <string>
#    include <vector>

// test-ext-zc-devices.cpp
int  zc_device_legs(llama_zc_kind kind, size_t size);
bool zc_test_allow_missing(const char * what);
bool zc_test_skip_npu(std::string & why);

static int g_fail = 0;
#    define CHECK(c)                                                              \
        do {                                                                      \
            if (!(c)) {                                                           \
                std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
                g_fail++;                                                         \
            }                                                                     \
        } while (0)

static std::vector<unsigned char> make_file(const std::string & path, size_t n) {
    std::vector<unsigned char> d(n);
    unsigned                   x = 12345;
    for (auto & b : d) {
        x = x * 1103515245u + 12345u;
        b = (unsigned char) (x >> 16);
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(d.data(), 1, n, f) != n) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(2);
    }
    std::fclose(f);
    return d;
}

// whether this file system takes O_DIRECT reads (tmpfs does not): then used_direct is expected
static bool fs_has_direct(const std::string & path) {
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        return false;
    }
    close(fd);
    return true;
}

static void run_kind(llama_zc_kind                      kind,
                     const char *                       name,
                     const std::string &                path,
                     const std::vector<unsigned char> & ref) {
    std::string                      err;
    std::unique_ptr<llama_zc_region> r(llama_zc_region::create(3 * 1024 * 1024 + 100, kind, err));
    if (!r) {
        if (kind == LLAMA_ZC_UDMABUF && std::getenv("LLAMA_ZC_TEST_ALLOW_NO_UDMABUF")) {
            std::printf("SKIP %s (LLAMA_ZC_TEST_ALLOW_NO_UDMABUF is set): %s\n", name, err.c_str());
            return;
        }
        std::string why;
        if (kind == LLAMA_ZC_NPU_HOST && zc_test_skip_npu(why)) {  // only a missing NPU or runtime, never an error
            std::printf("SKIP %s (LLAMA_ZC_TEST_ALLOW_NO_DEVICE names npu): %s\n", name, why.c_str());
            return;
        }
        std::fprintf(stderr, "FAIL create %s: %s%s\n", name, err.c_str(),
                     kind == LLAMA_ZC_UDMABUF  ? " (set LLAMA_ZC_TEST_ALLOW_NO_UDMABUF=1 to skip this case)" :
                     kind == LLAMA_ZC_NPU_HOST ? " (set LLAMA_ZC_TEST_ALLOW_NO_DEVICE=npu to skip this case)" :
                                                 "");
        g_fail++;
        return;
    }
    const size_t page = llama_zc_page_size();
    const bool   dio  = fs_has_direct(path);
    CHECK(r->ptr() != nullptr);
    CHECK(((uintptr_t) r->ptr() % page) == 0);
    CHECK(r->size() % page == 0);
    CHECK(r->size() >= 3 * 1024 * 1024 + 100);
    CHECK((r->fd() >= 0) == (kind != LLAMA_ZC_ANON));
    CHECK(r->kind() == kind);
    CHECK((r->ze_context() != nullptr) == (kind == LLAMA_ZC_NPU_HOST));
    CHECK(r->host_pinnable() || kind == LLAMA_ZC_NPU_HOST);  // anon and udmabuf map ordinary pages
    std::printf("%s region: %zu bytes, fd=%s, host_pinnable=%d\n", name, r->size(), r->fd() >= 0 ? "yes" : "no",
                (int) r->host_pinnable());
    // ending a CPU write for the devices: the whole region, an empty range at the end, and a range past the end
    CHECK(r->sync_for_device(0, r->size(), err));
    CHECK(r->sync_for_device(r->size(), 0, err));
    CHECK(!r->sync_for_device(r->size() - page, page + 1, err));
    // whole file, direct (aligned part direct, tail buffered), then buffered, then an unaligned slice
    for (int direct = 0; direct < 2; direct++) {
        std::memset(r->ptr(), 0, r->size());
        bool used = false;
        bool ok   = r->fill_from_file(path, 0, ref.size(), direct != 0, err, 0, &used);
        if (!ok) {
            std::fprintf(stderr, "FAIL fill %s direct=%d: %s\n", name, direct, err.c_str());
            g_fail++;
            continue;
        }
        CHECK(std::memcmp(r->ptr(), ref.data(), ref.size()) == 0);
        CHECK(used == (direct && dio));
        std::printf("%s fill direct=%d used_direct=%d ok\n", name, direct, (int) used);
    }
    // a 32-byte aligned file offset (GGUF tensor data) with the same misalignment in the region: head and tail
    // buffered, middle O_DIRECT
    {
        std::memset(r->ptr(), 0, r->size());
        bool used = false;
        CHECK(r->fill_from_file(path, 4096 + 32, 1000000, true, err, 32, &used));
        CHECK(std::memcmp((char *) r->ptr() + 32, ref.data() + 4096 + 32, 1000000) == 0);
        CHECK(used == dio);
        std::printf("%s fill offset=4128 region_off=32 used_direct=%d\n", name, (int) used);
    }
    // different misalignments: everything buffered, still correct
    std::memset(r->ptr(), 0, r->size());
    CHECK(r->fill_from_file(path, 4096 + 7, 100000, true, err, 4096, nullptr));
    CHECK(std::memcmp((char *) r->ptr() + 4096, ref.data() + 4096 + 7, 100000) == 0);
    // errors: past the end of the file, outside the region, missing file
    CHECK(!r->fill_from_file(path, ref.size() - 10, 100, true, err));
    CHECK(!r->fill_from_file(path, 0, r->size() + 1, true, err));
    CHECK(!r->fill_from_file(path + ".missing", 0, 10, true, err));
    // a region over the module's size limit fails with the limit named (or succeeds when the limit was raised)
    if (kind == LLAMA_ZC_UDMABUF) {
        std::string                      e2;
        std::unique_ptr<llama_zc_region> big(llama_zc_region::create(size_t(512) << 20, kind, e2));
        CHECK(big || e2.find("size_limit_mb") != std::string::npos);
        std::printf("udmabuf 512 MiB: %s\n", big ? "created" : e2.c_str());
    }
    // the dma-buf and the mapping see the same bytes (an exporter may refuse mmap of its dma-buf: allowed for
    // npu_host, whose importers are checked by the device legs)
    if (kind != LLAMA_ZC_ANON) {
        std::memset(r->ptr(), 0, r->size());
        CHECK(r->fill_from_file(path, 0, ref.size(), true, err));
        void * m = mmap(nullptr, r->size(), PROT_READ, MAP_SHARED, r->fd(), 0);
        if (m == MAP_FAILED && kind == LLAMA_ZC_NPU_HOST) {
            std::printf("NOTE %s: mmap of the dma-buf refused: %s\n", name, std::strerror(errno));
        } else {
            CHECK(m != MAP_FAILED);
        }
        if (m != MAP_FAILED) {
            CHECK(std::memcmp(m, ref.data(), ref.size()) == 0);
            munmap(m, r->size());
        }
    }
}

// default size of the device-leg region: the udmabuf module's size_limit_mb when it can be read (so a udmabuf region of
// the same size can be made; at most 256 MiB to keep the run short), else 64 MiB, the module's default limit
static size_t zc_default_size_mib() {
    long   v = 0;
    FILE * f = std::fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r");
    if (f) {
        if (std::fscanf(f, "%ld", &v) != 1) {
            v = 0;
        }
        std::fclose(f);
    }
    return v <= 0 ? 64 : v > 256 ? 256 : (size_t) v;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout and stderr lines in order under `2>&1 | tee`
    // temp file: the dir argument, else the build dir (ZC_TEST_DIR), never the source tree
    std::string  dir      = ZC_TEST_DIR;
    const char * kind_arg = nullptr;
    size_t       size_mib = zc_default_size_mib();
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--kind" && i + 1 < argc) {
            kind_arg = argv[++i];
        } else if (a == "--size" && i + 1 < argc) {
            size_mib = (size_t) std::strtoull(argv[++i], nullptr, 10);
        } else if (a.rfind("--", 0) == 0) {
            std::fprintf(stderr, "usage: %s [dir] [--kind anon|udmabuf|npu_host] [--size MiB]\n", argv[0]);
            return 2;
        } else {
            dir = a;
        }
    }
    llama_zc_kind kind = LLAMA_ZC_ANON;
    if ((kind_arg && !llama_zc_kind_from_str(kind_arg, kind)) || size_mib == 0 || size_mib > 4096) {
        std::fprintf(stderr, "bad --kind or --size (kinds: npu_host, udmabuf, anon; size 1..4096 MiB)\n");
        return 2;
    }
    std::string path = dir + "/test-ext-zc-alloc.bin";
    auto ref = make_file(path, 3 * 1024 * 1024 + 100);  // not a multiple of the page size: exercises the buffered tail
    if (kind_arg) {
        run_kind(kind, llama_zc_kind_name(kind), path, ref);
        g_fail += zc_device_legs(kind, size_mib << 20);
    } else {
        run_kind(LLAMA_ZC_ANON, "anon", path, ref);
        run_kind(LLAMA_ZC_UDMABUF, "udmabuf", path, ref);
    }
    std::string err;
    CHECK(llama_zc_region::create(0, LLAMA_ZC_ANON, err) == nullptr);
    // kind names (--zc-kind, env LLAMA_EXT_ZC_KIND) and the default order
    CHECK(llama_zc_kind_order[0] == LLAMA_ZC_NPU_HOST);
    for (llama_zc_kind k : llama_zc_kind_order) {
        llama_zc_kind back = LLAMA_ZC_ANON;
        CHECK(llama_zc_kind_from_str(llama_zc_kind_name(k), back) && back == k);
    }
    llama_zc_kind k = LLAMA_ZC_UDMABUF;
    CHECK(!llama_zc_kind_from_str("auto", k) && !llama_zc_kind_from_str("", k) && !llama_zc_kind_from_str("gpu", k));
    CHECK(k == LLAMA_ZC_UDMABUF);  // left as it was
    // run-time switch states, same binary
    unsetenv("LLAMA_EXT_ZERO_COPY");
    CHECK(!llama_zc_enabled());
    setenv("LLAMA_EXT_ZERO_COPY", "auto", 1);
    CHECK(!llama_zc_enabled());
    setenv("LLAMA_EXT_ZERO_COPY", "0", 1);
    CHECK(!llama_zc_enabled());
    setenv("LLAMA_EXT_ZERO_COPY", "1", 1);
    CHECK(llama_zc_enabled());
    unlink(path.c_str());
    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
