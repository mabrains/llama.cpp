// paths: the transfer paths an offloaded model uses, measured as the runtime would use them.
//   paths <file> [MiB]
//   1. SSD -> RAM  : O_DIRECT reads into pinned host buffers, 1 and 4 reader threads (page cache bypassed)
//   2. SSD -> VRAM : the same reads, each buffer copied to the GPU with cudaMemcpyAsync while the next one is read
//   3. RAM -> VRAM in expert-sized pieces: pinned 1, 2, 4, 8 MiB copies (an expert slice per copy), GB/s and us/copy
//   4. contention  : RAM -> VRAM pinned while 8 CPU threads stream RAM, and the CPU stream rate during the copies
// Output lines are "<name>  <value> GB/s" (or us), parsed by hwdetect.measure_paths.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// O_DIRECT reads of [0, total) in `chunk` pieces by `nthreads` readers; when dev != nullptr each piece is copied to
// the GPU (one stream per reader, the copy of piece i overlaps the read of piece i+1). Returns GB/s.
static double ssd_read(const char * path, size_t total, size_t chunk, int nthreads, char * dev) {
    int fd0 = open(path, O_RDONLY);
    if (fd0 >= 0) {
        posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
        close(fd0);
    }
    std::atomic<size_t> next{ 0 };
    std::atomic<bool>   fail{ false };
    auto                worker = [&](int t) {
        int fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) {
            fail = true;
            return;
        }
        char * buf[2];
        CK(cudaHostAlloc((void **) &buf[0], chunk, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **) &buf[1], chunk, cudaHostAllocDefault));
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaEvent_t ev[2];
        CK(cudaEventCreate(&ev[0]));
        CK(cudaEventCreate(&ev[1]));
        bool used[2] = { false, false };
        int  b       = 0;
        for (size_t off = next.fetch_add(chunk); off < total; off = next.fetch_add(chunk)) {
            if (used[b]) {
                CK(cudaEventSynchronize(ev[b]));  // the copy that used this buffer is done
            }
            size_t  n = std::min(chunk, total - off);
            ssize_t r = pread(fd, buf[b], (n + 4095) / 4096 * 4096, (off_t) off);
            if (r <= 0) {
                fail = true;
                break;
            }
            if (dev) {
                CK(cudaMemcpyAsync(dev + (size_t) t * chunk, buf[b], n, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev[b], st));
                used[b] = true;
            }
            b ^= 1;
        }
        CK(cudaStreamSynchronize(st));
        cudaFreeHost(buf[0]);
        cudaFreeHost(buf[1]);
        cudaStreamDestroy(st);
        close(fd);
    };
    double                   t0 = now();
    std::vector<std::thread> th;
    for (int t = 0; t < nthreads; t++) {
        th.emplace_back(worker, t);
    }
    for (auto & x : th) {
        x.join();
    }
    double dt = now() - t0;
    return fail ? -1.0 : total / dt / 1e9;
}

static std::atomic<bool>      g_stop{ false };
static std::atomic<long long> g_bytes{ 0 };

static void ram_stream(const float * a, size_t n) {
    double acc = 0;
    while (!g_stop) {
        for (size_t i = 0; i < n; i += 16) {
            acc += a[i];
        }
        g_bytes += (long long) (n * sizeof(float));
    }
    if (acc == 12345.678) {
        printf("x");
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: paths <file> [MiB]\n");
        return 1;
    }
    const char * path = argv[1];
    size_t       mib  = argc > 2 ? (size_t) atol(argv[2]) : 2048;
    struct stat  stt;
    if (stat(path, &stt) != 0) {
        perror("stat");
        return 1;
    }
    size_t       total = std::min((size_t) stt.st_size / 4096 * 4096, mib << 20);
    const size_t chunk = 8 << 20;
    char *       dev;
    CK(cudaMalloc((void **) &dev, 8 * chunk));

    printf("file %.2f GiB, %zu MiB per test, chunk %zu MiB\n", stt.st_size / 1073741824.0, total >> 20, chunk >> 20);
    printf("SSD->RAM O_DIRECT 1 thread   %.2f GB/s\n", ssd_read(path, total, chunk, 1, nullptr));
    printf("SSD->RAM O_DIRECT 4 threads  %.2f GB/s\n", ssd_read(path, total, chunk, 4, nullptr));
    printf("SSD->VRAM O_DIRECT 1 thread  %.2f GB/s\n", ssd_read(path, total, chunk, 1, dev));
    printf("SSD->VRAM O_DIRECT 4 threads %.2f GB/s\n", ssd_read(path, total, chunk, 4, dev));

    // expert-sized pinned uploads
    char * host;
    CK(cudaHostAlloc((void **) &host, 64 << 20, cudaHostAllocDefault));
    memset(host, 1, 64 << 20);
    for (size_t piece : { 1u << 20, 2u << 20, 4u << 20, 8u << 20 }) {
        int n = (int) ((1024u << 20) / piece);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        for (int i = 0; i < n; i++) {
            CK(cudaMemcpyAsync(dev + (i % 8) * piece, host + (i % 8) * piece, piece, cudaMemcpyHostToDevice));
        }
        CK(cudaDeviceSynchronize());
        double dt = now() - t0;
        printf("RAM->VRAM pinned %zu MiB pieces  %.2f GB/s  %.1f us/copy\n", piece >> 20, n * (double) piece / dt / 1e9,
               dt / n * 1e6);
    }

    // contention: pinned H2D while 8 threads stream a 1 GiB RAM buffer
    size_t  nf = (1u << 30) / sizeof(float);
    float * a  = (float *) malloc(nf * sizeof(float));
    for (size_t i = 0; i < nf; i++) {
        a[i] = (float) (i & 255);
    }
    auto h2d = [&](double secs) {
        CK(cudaDeviceSynchronize());
        double t0   = now();
        size_t done = 0;
        while (now() - t0 < secs) {
            CK(cudaMemcpyAsync(dev, host, 64 << 20, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            done += 64 << 20;
        }
        return done / (now() - t0) / 1e9;
    };
    double alone = h2d(1.5);
    g_stop       = false;
    g_bytes      = 0;
    std::vector<std::thread> cpu;
    double                   tc0 = now();
    for (int t = 0; t < 8; t++) {
        cpu.emplace_back(ram_stream, a + t * (nf / 8), nf / 8);
    }
    double busy = h2d(2.0);
    g_stop      = true;
    for (auto & x : cpu) {
        x.join();
    }
    double cpu_rate = g_bytes / (now() - tc0) / 1e9;
    printf("RAM->VRAM pinned alone  %.2f GB/s\n", alone);
    printf("RAM->VRAM pinned under 8-thread RAM stream  %.2f GB/s\n", busy);
    printf("RAM stream 8 threads during RAM->VRAM  %.2f GB/s\n", cpu_rate);
    free(a);
    cudaFreeHost(host);
    cudaFree(dev);
    return 0;
}
