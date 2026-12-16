// Multi-threaded RAM read bandwidth (what CPU-offloaded weights are bound by). Build: gcc -O3 -fopenmp
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char ** argv) {
    size_t     bytes = (argc > 1 ? strtoull(argv[1], 0, 10) : 2048) << 20, n = bytes / 8;
    uint64_t * a = aligned_alloc(64, bytes);
    memset(a, 1, bytes);
    for (int threads = 1; threads <= omp_get_max_threads(); threads *= 2) {
        double best = 0;
        for (int r = 0; r < 5; r++) {
            uint64_t acc = 0;
            double   t   = omp_get_wtime();
#pragma omp parallel for num_threads(threads) reduction(^ : acc)
            for (size_t i = 0; i < n; i++) {
                acc ^= a[i];
            }
            t = omp_get_wtime() - t;
            if (bytes / t / 1e9 > best) {
                best = bytes / t / 1e9;
            }
            if (acc == 42) {
                puts("");
            }
        }
        printf("RAM read, %2d threads: %.1f GB/s\n", threads, best);
    }
    return 0;
}
