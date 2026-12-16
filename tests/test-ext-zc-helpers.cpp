// tools/optimizer P2-T20: the pure helpers of the -lm zero-copy load mode (built only with LLAMA_EXT_ZERO_COPY):
// region placement, the udmabuf limit and the RAM room / fit decision, the last two read from a fake sysfs, /proc and
// cgroup tree under the build dir
#if defined(LLAMA_EXT_ZERO_COPY) && defined(__linux__)
#    include "../src/ext/llama-zc-alloc.h"

#    include <sys/stat.h>
#    include <unistd.h>

#    include <cstdint>
#    include <cstdio>
#    include <initializer_list>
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

static const uint64_t MiB = 1024ull * 1024;
static const uint64_t GiB = 1024ull * MiB;

static std::vector<std::string> g_files;  // removed at the end
static std::vector<std::string> g_dirs;

static void make_dirs(const std::string & path) {
    for (size_t pos = 1; pos != std::string::npos; pos = path.find('/', pos + 1)) {
        const std::string d = path.substr(0, pos);
        if (mkdir(d.c_str(), 0700) == 0) {
            g_dirs.push_back(d);
        }
    }
    if (mkdir(path.c_str(), 0700) == 0) {
        g_dirs.push_back(path);
    }
}

static void write_text(const std::string & path, const std::string & text) {
    make_dirs(path.substr(0, path.rfind('/')));
    FILE * f = std::fopen(path.c_str(), "w");
    CHECK(f != nullptr);
    if (f) {
        std::fputs(text.c_str(), f);
        std::fclose(f);
        g_files.push_back(path);
    }
}

static void test_place() {
    const uint64_t offsets[] = { 0, 32, 512, 4128, 5388544, (1ull << 40) + 96 };
    const size_t   aligns[]  = { 512, 4096 };
    for (uintptr_t base = 0x7f0000000000; base < 0x7f0000000000 + 3 * 4096; base += 4096) {
        for (uintptr_t mis : { 0, 1, 7, 32, 100, 511, 4095 }) {
            const void * b = (const void *) (base + mis);
            for (size_t a : aligns) {
                for (uint64_t fo : offsets) {
                    const size_t off = llama_zc_region::place(b, fo, a);
                    CHECK(off < a);  // so the region needs at most span + a bytes
                    CHECK((base + mis + off) % a == fo % a);
                    // every later byte keeps the congruence: a tensor 4128 bytes further in
                    CHECK((base + mis + off + 4128) % a == (fo + 4128) % a);
                }
            }
            CHECK(llama_zc_region::place(b, 4128, 1) == 0);
            CHECK(llama_zc_region::place(b, 4128, 0) == 0);
        }
    }
    // a page-aligned region and a 32-byte aligned GGUF offset: the tensor keeps the file's 32-byte alignment
    const size_t off = llama_zc_region::place((const void *) (uintptr_t) 0x7f0000000000, 5388544 + 32, 512);
    CHECK(off == (5388544 + 32) % 512);
    CHECK(off % 32 == 0);
}

static void test_udmabuf_limit(const std::string & dir) {
    const std::string p = dir + "/sys/size_limit_mb";
    write_text(p, "64\n");
    CHECK(llama_zc_udmabuf_limit(p.c_str()) == 64 * MiB);
    write_text(p, "4096\n");
    CHECK(llama_zc_udmabuf_limit(p.c_str()) == 4096 * MiB);
    write_text(p, "0\n");
    CHECK(llama_zc_udmabuf_limit(p.c_str()) == 0);
    write_text(p, "-5\n");
    CHECK(llama_zc_udmabuf_limit(p.c_str()) == 0);
    write_text(p, "none\n");
    CHECK(llama_zc_udmabuf_limit(p.c_str()) == 0);
    CHECK(llama_zc_udmabuf_limit((dir + "/sys/missing").c_str()) == 0);
    // this machine: 0 without the module, else a whole number of MiB
    CHECK(llama_zc_udmabuf_limit() % MiB == 0);
}

static void test_ram_room(const std::string & dir) {
    const std::string proc = dir + "/proc";
    const std::string cg   = dir + "/cgroup";
    write_text(proc + "/meminfo",
               "MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\n");
    write_text(proc + "/self/cgroup", "0::/user.slice/user-7.slice/session-1.scope\n");
    write_text(cg + "/user.slice/memory.max", "max\n");
    write_text(cg + "/user.slice/memory.high", "max\n");
    write_text(cg + "/user.slice/user-7.slice/memory.max", std::to_string(27 * GiB) + "\n");
    write_text(cg + "/user.slice/user-7.slice/memory.high", std::to_string(26 * GiB) + "\n");
    // anon_thp first: the key must match the whole word
    write_text(cg + "/user.slice/user-7.slice/memory.stat", "anon_thp 999999999999\nanon " + std::to_string(10 * GiB) +
                                                                "\nfile " + std::to_string(5 * GiB) + "\nshmem " +
                                                                std::to_string(1 * GiB) + "\n");
    make_dirs(cg + "/user.slice/user-7.slice/session-1.scope");  // no limits of its own

    llama_zc_ram_room r = llama_zc_read_ram_room(proc, cg);
    CHECK(r.bytes == 15 * GiB);  // 26 GiB (memory.high) - 11 GiB (anon + shmem) < MemAvailable 19.07 GiB
    CHECK(r.source == "cgroup /user.slice/user-7.slice memory.high");
    CHECK(r.detail.find("MemAvailable") != std::string::npos);
    CHECK(llama_zc_ram_fits(10 * GiB, r, 0));
    CHECK(llama_zc_ram_fits(15 * GiB, r, 0));
    CHECK(!llama_zc_ram_fits(15 * GiB + 1, r, 0));
    CHECK(llama_zc_ram_fits(10 * GiB, r, 5 * GiB));
    CHECK(!llama_zc_ram_fits(10 * GiB, r, 5 * GiB + 1));
    CHECK(!llama_zc_ram_fits(1, r, UINT64_MAX));

    // a smaller MemAvailable wins
    write_text(proc + "/meminfo", "MemAvailable:    4194304 kB\n");
    r = llama_zc_read_ram_room(proc, cg);
    CHECK(r.bytes == 4 * GiB);
    CHECK(r.source == "MemAvailable");

    // usage above the limit: no room
    write_text(proc + "/meminfo", "MemAvailable:   20000000 kB\n");
    write_text(cg + "/user.slice/user-7.slice/memory.stat", "anon " + std::to_string(30 * GiB) + "\nshmem 0\n");
    r = llama_zc_read_ram_room(proc, cg);
    CHECK(r.bytes == 0);
    CHECK(!llama_zc_ram_fits(1, r, 0));

    // inside a cgroup namespace the process's own cgroup is "/": its limit files sit at the cgroup root
    write_text(proc + "/self/cgroup", "0::/\n");
    write_text(cg + "/memory.max", std::to_string(3 * GiB) + "\n");
    write_text(cg + "/memory.stat", "anon " + std::to_string(1 * GiB) + "\nshmem 0\n");
    r = llama_zc_read_ram_room(proc, cg);
    CHECK(r.bytes == 2 * GiB);
    CHECK(r.source == "cgroup / memory.max");
    std::remove((cg + "/memory.max").c_str());
    std::remove((cg + "/memory.stat").c_str());

    // nothing readable: unknown room, regions allowed
    r = llama_zc_read_ram_room(dir + "/none", dir + "/none");
    CHECK(r.bytes == UINT64_MAX);
    CHECK(r.source.empty());
    CHECK(llama_zc_ram_fits(1000 * GiB, r, 0));

    // this machine: readable, and some room
    r = llama_zc_read_ram_room();
    CHECK(r.bytes > 0);
}

int main(int argc, char ** argv) {
    // fake trees under argv[1], else the build dir (ZC_TEST_DIR), never the source tree
    const std::string dir =
        std::string(argc > 1 ? argv[1] : ZC_TEST_DIR) + "/test-ext-zc-helpers." + std::to_string((long) getpid());
    make_dirs(dir);
    test_place();
    test_udmabuf_limit(dir);
    test_ram_room(dir);
    for (auto it = g_files.rbegin(); it != g_files.rend(); ++it) {
        unlink(it->c_str());
    }
    for (auto it = g_dirs.rbegin(); it != g_dirs.rend(); ++it) {
        rmdir(it->c_str());
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

#endif  // LLAMA_EXT_ZERO_COPY && __linux__
