// Cold-read SSD benchmark for sizing mmap-streamed MoE experts (llama.cpp reads weights through mmap).
// Before every test the file is dropped from the page cache with posix_fadvise(DONTNEED) (no root needed),
// and mincore() confirms how much was still resident. The file is opened read-only and never written.
// Build: gcc -O2 -pthread -o ssdread ssdread.c     Run: ./ssdread <big file>
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int             fd;
static size_t          fsize;
static unsigned char * map;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static double resident(void) {
    void *          m     = mmap(NULL, fsize, PROT_READ, MAP_SHARED, fd, 0);
    size_t          pages = (fsize + 4095) / 4096, res = 0;
    unsigned char * v = malloc(pages);
    mincore(m, fsize, v);
    for (size_t i = 0; i < pages; i++) {
        res += v[i] & 1;
    }
    free(v);
    munmap(m, fsize);
    return 100.0 * res / pages;
}

static void drop(void) {
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}

typedef struct {
    size_t *          blocks;
    size_t            n, bs;
    int               use_map;
    volatile uint64_t sink;
} job_t;

static void * worker(void * p) {
    job_t *  j   = p;
    char *   buf = aligned_alloc(4096, j->bs);
    uint64_t s   = 0;
    for (size_t i = 0; i < j->n; i++) {
        size_t off = j->blocks[i] * j->bs, len = off + j->bs > fsize ? fsize - off : j->bs;
        if (j->use_map) {
            for (size_t k = 0; k < len; k += 4096) {
                s += map[off + k];
            }
        } else if (pread(fd, buf, len, off) < 0) {
            perror("pread");
            exit(1);
        }
    }
    j->sink = s;
    free(buf);
    return NULL;
}

static void run(const char * name, size_t bs, int threads, int random, int use_map, size_t max_bytes) {
    drop();
    double pre = resident();
    size_t nb = (fsize + bs - 1) / bs, n = nb;
    if (max_bytes && n > max_bytes / bs) {
        n = max_bytes / bs;
    }
    size_t * blk = malloc(nb * sizeof *blk);
    for (size_t i = 0; i < nb; i++) {
        blk[i] = i;
    }
    if (random) {
        for (size_t i = nb - 1; i > 0; i--) {
            size_t k = (size_t) rand() % (i + 1), t = blk[i];
            blk[i] = blk[k];
            blk[k] = t;
        }
    }
    if (use_map) {
        map = mmap(NULL, fsize, PROT_READ, MAP_SHARED, fd, 0);
        madvise(map, fsize, getenv("ADV_NORMAL") ? MADV_NORMAL : (random ? MADV_RANDOM : MADV_SEQUENTIAL));
    }
    pthread_t th[64];
    job_t     jobs[64];
    size_t    per = n / threads;
    double    t0  = now();
    for (int t = 0; t < threads; t++) {
        jobs[t] = (job_t){ blk + t * per, t == threads - 1 ? n - t * per : per, bs, use_map, 0 };
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    for (int t = 0; t < threads; t++) {
        pthread_join(th[t], NULL);
    }
    double dt = now() - t0, bytes = (double) (n * bs > fsize ? fsize : n * bs);
    printf("%-34s %5.2f GB/s  (%6.0f MiB in %5.2f s, %4.1f%% cached before)\n", name, bytes / dt / 1e9, bytes / 1048576,
           dt, pre);
    if (use_map) {
        munmap(map, fsize);
    }
    free(blk);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file>\n", argv[0]);
        return 1;
    }
    fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 1;
    }
    struct stat st;
    fstat(fd, &st);
    fsize = st.st_size;
    srand(42);
    printf("file %.2f GiB\n", fsize / 1073741824.0);
    run("sequential pread 16 MiB, 1 thread", 16 << 20, 1, 0, 0, 0);
    run("sequential pread 16 MiB, 4 threads", 16 << 20, 4, 0, 0, 0);
    run("random pread 1 MiB, 1 thread", 1 << 20, 1, 1, 0, 1024u << 20);
    run("random pread 1 MiB, 8 threads", 1 << 20, 8, 1, 0, 0);
    run("random pread 4 MiB, 8 threads", 4 << 20, 8, 1, 0, 0);
    run("random pread 256 KiB, 8 threads", 256 << 10, 8, 1, 0, 1024u << 20);
    run("mmap sequential touch, 1 thread", 16 << 20, 1, 0, 1, 0);
    run("mmap random 2 MiB chunks, 8 thr", 2 << 20, 8, 1, 1, 0);
    run("mmap random 2 MiB chunks, 16 thr", 2 << 20, 16, 1, 1, 0);
    drop();
    return 0;
}
