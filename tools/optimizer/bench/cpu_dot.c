// int8 dot-product throughput per CPU set, for the hwdetect machine profile ("CPU scaling across P-cores and E-cores").
// Each thread is pinned to one CPU of the given set and runs a quantized-matmul-like inner loop:
//   * "l2"  : a 256 KiB block that stays in L2 -> pure compute ceiling of the set (GOPS, 1 MAC = 2 ops)
//   * "ram" : a 64 MiB block per thread streamed from RAM -> the bandwidth-bound figure
// Uses whatever the compiler enabled with -march=native: AVX-512 VNNI, AVX-VNNI, AVX2, ARM NEON dot, or scalar.
// Build:  gcc -O3 -march=native -fopenmp -o cpu_dot cpu_dot.c -lpthread
// Run:    ./cpu_dot 0-7 8-23 0-23          (CPU lists; each is measured in turn; prints JSON lines)
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#    include <immintrin.h>
#endif
#if defined(__aarch64__)
#    include <arm_neon.h>
#endif

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static const char * isa_name(void) {
#if defined(__AVX512VNNI__)
    return "avx512_vnni";
#elif defined(__AVXVNNI__)
    return "avx_vnni";
#elif defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "neon_dotprod";
#elif defined(__ARM_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

// dot of n bytes (n % 64 == 0) of u8 x s8, accumulate into int32 lanes; returns a checksum to keep the work alive
static int64_t dot_block(const uint8_t * a, const int8_t * b, size_t n) {
    int64_t sum = 0;
#if defined(__AVX512VNNI__)
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    for (size_t i = 0; i < n; i += 128) {
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512((const void *) (a + i)),
                                   _mm512_loadu_si512((const void *) (b + i)));
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512((const void *) (a + i + 64)),
                                   _mm512_loadu_si512((const void *) (b + i + 64)));
    }
    sum = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVXVNNI__)
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256(), acc2 = _mm256_setzero_si256(),
            acc3 = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 128) {
        acc0 = _mm256_dpbusd_avx_epi32(acc0, _mm256_loadu_si256((const void *) (a + i)),
                                       _mm256_loadu_si256((const void *) (b + i)));
        acc1 = _mm256_dpbusd_avx_epi32(acc1, _mm256_loadu_si256((const void *) (a + i + 32)),
                                       _mm256_loadu_si256((const void *) (b + i + 32)));
        acc2 = _mm256_dpbusd_avx_epi32(acc2, _mm256_loadu_si256((const void *) (a + i + 64)),
                                       _mm256_loadu_si256((const void *) (b + i + 64)));
        acc3 = _mm256_dpbusd_avx_epi32(acc3, _mm256_loadu_si256((const void *) (a + i + 96)),
                                       _mm256_loadu_si256((const void *) (b + i + 96)));
    }
    __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
    int32_t tmp[8];
    _mm256_storeu_si256((void *) tmp, acc);
    for (int k = 0; k < 8; k++) {
        sum += tmp[k];
    }
#elif defined(__AVX2__)
    __m256i       acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t i = 0; i < n; i += 64) {
        __m256i p0 = _mm256_maddubs_epi16(_mm256_loadu_si256((const void *) (a + i)),
                                          _mm256_loadu_si256((const void *) (b + i)));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_loadu_si256((const void *) (a + i + 32)),
                                          _mm256_loadu_si256((const void *) (b + i + 32)));
        acc0       = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        acc1       = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    int32_t tmp[8];
    _mm256_storeu_si256((void *) tmp, acc);
    for (int k = 0; k < 8; k++) {
        sum += tmp[k];
    }
#elif defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (size_t i = 0; i < n; i += 32) {
        acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(a + i)), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(a + i + 16)), vld1q_s8(b + i + 16));
    }
    sum = vaddvq_s32(vaddq_s32(acc0, acc1));
#else
    for (size_t i = 0; i < n; i++) {
        sum += (int32_t) a[i] * (int32_t) b[i];
    }
#endif
    return sum;
}

typedef struct {
    int     cpu;
    size_t  bytes;
    double  seconds;
    double  gops;
    int64_t sink;
} job_t;

static void * worker(void * p) {
    job_t *   j = p;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(j->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    uint8_t * a = aligned_alloc(64, j->bytes);
    int8_t *  b = aligned_alloc(64, j->bytes);
    if (getenv("CPU_DOT_FILL_RANDOM")) {  // pseudo-random fill: rules out any constant-propagation or dedup effect
        uint64_t x = 0x9E3779B97F4A7C15ull + (uint64_t) j->cpu;
        for (size_t i = 0; i < j->bytes; i++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            a[i] = (uint8_t) x;
            b[i] = (int8_t) (x >> 8);
        }
    } else {
        memset(a, 3, j->bytes);
        memset(b, 5, j->bytes);
    }
    int64_t s      = 0;
    size_t  passes = 0;
    double  t0     = now(), t;
    do {
        s += dot_block(a, b, j->bytes);
        passes++;
        t = now();
    } while (t - t0 < j->seconds);
    // 1 MAC per byte pair = 2 ops
    j->gops = 2.0 * (double) passes * (double) j->bytes / (t - t0) / 1e9;
    j->sink = s;
    free(a);
    free(b);
    return NULL;
}

static int parse_list(const char * s, int * cpus, int max) {
    int  n = 0;
    char buf[1024];
    strncpy(buf, s, sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    for (char * tok = strtok(buf, ","); tok && n < max; tok = strtok(NULL, ",")) {
        int lo, hi;
        if (sscanf(tok, "%d-%d", &lo, &hi) == 2) {
            for (int c = lo; c <= hi && n < max; c++) {
                cpus[n++] = c;
            }
        } else if (sscanf(tok, "%d", &lo) == 1) {
            cpus[n++] = lo;
        }
    }
    return n;
}

static void run_set(const char * name, const int * cpus, int n, size_t bytes, double seconds, const char * kind) {
    pthread_t th[1024];
    job_t     jobs[1024];
    for (int i = 0; i < n; i++) {
        jobs[i] = (job_t){ cpus[i], bytes, seconds, 0, 0 };
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    double total = 0, mn = 1e30, mx = 0;
    for (int i = 0; i < n; i++) {
        pthread_join(th[i], NULL);
        total += jobs[i].gops;
        if (jobs[i].gops < mn) {
            mn = jobs[i].gops;
        }
        if (jobs[i].gops > mx) {
            mx = jobs[i].gops;
        }
    }
    printf(
        "{\"set\": \"%s\", \"kind\": \"%s\", \"threads\": %d, \"bytes_per_thread\": %zu, \"isa\": \"%s\", "
        "\"gops_total\": %.1f, \"gops_per_thread_min\": %.1f, \"gops_per_thread_max\": %.1f, \"stream_gbps_equiv\": "
        "%.1f}\n",
        name, kind, n, bytes, isa_name(), total, mn, mx,
        total / 2.0 * 2.0 / 1.0 /* 2 bytes read per MAC = 2 ops -> GB/s = GOPS */);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <cpulist> [<cpulist> ...]   e.g. %s 0-7 8-23 0-23\n", argv[0], argv[0]);
        return 1;
    }
    double seconds = getenv("CPU_DOT_SECONDS") ? atof(getenv("CPU_DOT_SECONDS")) : 1.0;
    for (int a = 1; a < argc; a++) {
        int cpus[1024];
        int n = parse_list(argv[a], cpus, 1024);
        if (n <= 0) {
            continue;
        }
        run_set(argv[a], cpus, n, 256u << 10, seconds, "l2");  // 256 KiB x 2 arrays: fits the L2 of any modern core
        size_t ram_mib = getenv("CPU_DOT_RAM_MIB") ? (size_t) atoi(getenv("CPU_DOT_RAM_MIB")) : 64;
        run_set(argv[a], cpus, n, ram_mib << 20, seconds,
                "ram");  // per-thread block (default 64 MiB) x 2 arrays: streams from RAM
        run_set(argv[a], cpus, 1, 256u << 10, seconds, "l2_1thread");
    }
    return 0;
}
