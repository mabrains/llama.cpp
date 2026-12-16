// Memory bandwidth probe for LLM sizing (llama.cpp optimizer, tools/optimizer/bench).
// - VRAM read bandwidth with a streaming-read kernel (what decode is bound by)
// - VRAM device-to-device copy (cudaMemcpy, counts read + write)
// - RAM <-> VRAM over PCIe, pinned and pageable (what layer / KV offloading costs)
// - usable free VRAM after the CUDA context exists
// Build: nvcc -O3 -arch=sm_<cc> -o membw membw.cu (hwdetect --build-bench does it)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e = (x);                                                          \
        if (e != cudaSuccess) {                                                       \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

__global__ void read_kernel(const int4 * __restrict__ p, size_t n, int * out) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        int4 v = __ldcs(p + i);  // streaming load, bypass L2 persistence
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) {
        *out = 1;  // keep the loads alive
    }
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    size_t         mib   = argc > 1 ? strtoull(argv[1], 0, 10) : 1024;
    size_t         bytes = mib << 20;
    int            reps  = 10;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(cudaFree(0));
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    int memclk_khz = 0, busw = 0;
    cudaDeviceGetAttribute(&memclk_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0);
    printf("device: %s, SMs %d, L2 %d MiB, bus %d bit, mem clock %d MHz\n", prop.name, prop.multiProcessorCount,
           prop.l2CacheSize >> 20, busw, memclk_khz / 1000);
    printf("VRAM after CUDA context: free %.0f MiB of %.0f MiB\n", free_b / 1048576.0, total_b / 1048576.0);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    char *d_a, *d_b;
    int * d_out;
    CK(cudaMalloc(&d_a, bytes));
    CK(cudaMalloc(&d_b, bytes));
    CK(cudaMalloc(&d_out, sizeof(int)));
    CK(cudaMemset(d_a, 1, bytes));
    CK(cudaMemset(d_b, 2, bytes));

    // 1. streaming read
    int                 blocks = prop.multiProcessorCount * 8;
    std::vector<double> rd;
    for (int r = 0; r < reps + 2; r++) {
        CK(cudaEventRecord(e0));
        read_kernel<<<blocks, 512>>>((const int4 *) d_a, bytes / 16, d_out);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        if (r >= 2) {
            rd.push_back(bytes / (time_ms(e0, e1) / 1e3) / 1e9);
        }
    }
    printf("VRAM read  (kernel, %zu MiB): median %.1f GB/s, max %.1f GB/s\n", mib, median(rd),
           *std::max_element(rd.begin(), rd.end()));

    // 2. device-to-device copy (read + write)
    std::vector<double> dd;
    for (int r = 0; r < reps + 2; r++) {
        CK(cudaEventRecord(e0));
        CK(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice));
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        if (r >= 2) {
            dd.push_back(2.0 * bytes / (time_ms(e0, e1) / 1e3) / 1e9);
        }
    }
    printf("VRAM D2D copy (read+write): median %.1f GB/s\n", median(dd));

    // 3. host <-> device, pinned and pageable
    void * h_pin;
    CK(cudaMallocHost(&h_pin, bytes));
    memset(h_pin, 3, bytes);
    char * h_page = (char *) malloc(bytes);
    memset(h_page, 4, bytes);

    struct {
        const char * name;
        void *       h;
    } hs[] = {
        { "pinned",   h_pin  },
        { "pageable", h_page }
    };

    for (auto & h : hs) {
        std::vector<double> h2d, d2h;
        for (int r = 0; r < 6; r++) {
            CK(cudaEventRecord(e0));
            CK(cudaMemcpy(d_a, h.h, bytes, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            if (r >= 1) {
                h2d.push_back(bytes / (time_ms(e0, e1) / 1e3) / 1e9);
            }
            CK(cudaEventRecord(e0));
            CK(cudaMemcpy(h.h, d_a, bytes, cudaMemcpyDeviceToHost));
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            if (r >= 1) {
                d2h.push_back(bytes / (time_ms(e0, e1) / 1e3) / 1e9);
            }
        }
        printf("RAM->VRAM %-8s: median %.1f GB/s | VRAM->RAM %-8s: median %.1f GB/s\n", h.name, median(h2d), h.name,
               median(d2h));
    }
    CK(cudaFreeHost(h_pin));
    free(h_page);
    CK(cudaFree(d_a));
    CK(cudaFree(d_b));
    CK(cudaFree(d_out));
    return 0;
}
