// tools/optimizer P2-T18: zero-copy allocator test (built only with LLAMA_EXT_ZERO_COPY)
#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)
#    include "../src/ext/llama-zc-alloc.h"

#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>

#    include <cstdint>
#    include <cstdio>
#    include <cstdlib>
#    include <cstring>
#    include <memory>
#    include <string>
#    include <vector>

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
        std::fprintf(stderr, "FAIL create %s: %s%s\n", name, err.c_str(),
                     kind == LLAMA_ZC_UDMABUF ? " (set LLAMA_ZC_TEST_ALLOW_NO_UDMABUF=1 to skip this case)" : "");
        g_fail++;
        return;
    }
    const size_t page = llama_zc_page_size();
    const bool   dio  = fs_has_direct(path);
    CHECK(r->ptr() != nullptr);
    CHECK(((uintptr_t) r->ptr() % page) == 0);
    CHECK(r->size() % page == 0);
    CHECK(r->size() >= 3 * 1024 * 1024 + 100);
    CHECK((r->fd() >= 0) == (kind == LLAMA_ZC_UDMABUF));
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
    // the dma-buf and the mapping see the same bytes
    if (kind == LLAMA_ZC_UDMABUF) {
        std::memset(r->ptr(), 0, r->size());
        CHECK(r->fill_from_file(path, 0, ref.size(), true, err));
        void * m = mmap(nullptr, r->size(), PROT_READ, MAP_SHARED, r->fd(), 0);
        CHECK(m != MAP_FAILED);
        if (m != MAP_FAILED) {
            CHECK(std::memcmp(m, ref.data(), ref.size()) == 0);
            munmap(m, r->size());
        }
    }
}

int main(int argc, char ** argv) {
    // temp file: argv[1], else the build dir (ZC_TEST_DIR), never the source tree
    std::string dir  = argc > 1 ? argv[1] : ZC_TEST_DIR;
    std::string path = dir + "/test-ext-zc-alloc.bin";
    auto ref = make_file(path, 3 * 1024 * 1024 + 100);  // not a multiple of the page size: exercises the buffered tail
    run_kind(LLAMA_ZC_ANON, "anon", path, ref);
    run_kind(LLAMA_ZC_UDMABUF, "udmabuf", path, ref);
    std::string err;
    CHECK(llama_zc_region::create(0, LLAMA_ZC_ANON, err) == nullptr);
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
