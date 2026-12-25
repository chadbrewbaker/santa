/* The clock side of santa timings. AI-assisted (Claude), human review required. MIT.
   Runs every generated loop next to a loop of dependent additions (one cycle each) and prints the ratio, on a fast core ("P") and, on a Mac, on an
   efficiency core ("E"). Then: the clock, the price of a mispredicted branch, and a chain of loads through 16 KB to 256 MB. */
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
static double fast_share(int start) {                          /* the share of this process's cycles spent on fast cores since start */
    static uint64_t p, a;
    struct rusage_info_v6 u;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&u)) return -1;
    double s = u.ri_cycles > a ? (double)(u.ri_pcycles - p) / (double)(u.ri_cycles - a) : -1;
    if (start) p = u.ri_pcycles, a = u.ri_cycles;
    return s;
}
#endif
typedef void (*fn)(uint64_t n, void *mem);
extern const fn santa_table[];
extern const uint64_t santa_units[], santa_count;
static __thread sigjmp_buf env;
static void bad(int s) { siglongjmp(env, s); }
static double now(void) {
#ifdef __APPLE__
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1e9 + t.tv_nsec;
#endif
}
static int up(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double once(int i, uint64_t n, void *m) { double t = now(); santa_table[i](n, m); return (now() - t) / (double)(n * santa_units[i]); }
#define R 25
static double add_ns(void *m, double us) { return once(0, (uint64_t)(us * 1000 / 208 * 3) + 1, m); }
static uint64_t s = 88172645463325252ull;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
__attribute__((noinline)) static uint64_t walk(const uint8_t *b, long n) {
    uint64_t a = 0, c = 7;
    for (long i = 0; i < n; i++) { if (b[i]) { a += c; __asm__ volatile("" : "+r"(a)); } else { c ^= 5; __asm__ volatile("" : "+r"(c)); } }
    return a + c;
}
static volatile uint64_t sink;
static void *job(void *core) {
    const char *c = core;
#ifdef __APPLE__
    if (*c == 'P') pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    usleep(200000);
#endif
    uint8_t *mem;
    if (posix_memalign((void **)&mem, 16384, 65536)) return 0;
    memset(mem, 0, 65536);
    *(void **)mem = mem;
    enum { CELLS = 1024 };                                  /* 16 KB of cells, each with two pointers to the next in random order */
    static __thread uint16_t o[CELLS];
    for (int i = 0; i < CELLS; i++) o[i] = i;
    for (int i = CELLS - 1; i; i--) { int j = (int)(rnd() % (i + 1)); uint16_t t = o[i]; o[i] = o[j]; o[j] = t; }
    for (int i = 0; i < CELLS; i++) { void **p = (void **)(mem + 8192 + 16 * o[i]); p[0] = p[1] = mem + 8192 + 16 * o[(i + 1) % CELLS]; }
    for (int i = 0; i < CELLS; i++) {                       /* the same ring as offsets from +32768, and in units of 8 from +49152 */
        uint64_t to = 16 * (uint64_t)o[(i + 1) % CELLS], at = 16 * (uint64_t)o[i];
        *(uint64_t *)(mem + 32768 + at) = to;
        *(uint64_t *)(mem + 49152 + at) = to / 8;
    }
    for (double t = now(); now() - t < 2e8;) add_ns(mem, 100);
#ifdef __APPLE__
    fast_share(1);
#endif
    for (int i = 0; i < (int)santa_count; i++) {
        double r[R];
        if (sigsetjmp(env, 1)) { fprintf(stderr, "%s test %d stopped\n", c, i); continue; }
        double t = once(i, 3, mem);
        t = once(i, 10, mem);
        uint64_t n = (uint64_t)(80000 / (t * santa_units[i])) + 4;
        for (int k = 0; k < R; k++) {
            double a = add_ns(mem, 25), x = once(i, n, mem), b = add_ns(mem, 25);
            r[k] = x / ((a + b) / 2);
            memset(mem + 4096, 0, 256);
        }
        qsort(r, R, sizeof *r, up);
        printf("T\t%s\t%d\t%.3f\t%.3f\t%.3f\n", c, i, r[R / 2], r[R / 5], r[R - 1 - R / 5]);
    }
    double a[R], q[R];
    for (int k = 0; k < R; k++) a[k] = add_ns(mem, 400);
    qsort(a, R, sizeof *a, up);
    printf("F\t%s\tclock\t%.3f\tGHz\n", c, 1 / a[R / 2]);
    long n = 1 << 20;
    uint8_t *z = malloc(3 * n);
    for (long i = 0; i < n; i++) z[i] = 0, z[n + i] = 1, z[2 * n + i] = rnd() >> 40 & 1;
    for (int k = 0; k < R; k++) {
        double t0 = now(); sink = walk(z, n); double t1 = now(); sink = walk(z + n, n); double t2 = now(); sink = walk(z + 2 * n, n); double t3 = now();
        q[k] = ((t3 - t2) - ((t1 - t0) + (t2 - t1)) / 2) / (n / 2.0) / add_ns(mem, 50);
    }
    qsort(q, R, sizeof *q, up);
    printf("F\t%s\tmispredicted branch\t%.2f\tcycles\n", c, q[R / 2]);
    typedef struct line { struct line *next; uint64_t pad[15]; } line;
    size_t top = 256u << 20;
    line *l;
    if (posix_memalign((void **)&l, 16384, top)) return 0;
    uint32_t *p = malloc(top / 128 * 4);
    for (size_t kb = 16; kb <= top >> 10; kb *= 2) {
        uint32_t m = (uint32_t)(kb * 8);
        line *at = l;
        for (uint32_t i = 0; i < m; i++) p[i] = i;
        for (uint32_t i = m - 1; i; i--) { uint32_t j = (uint32_t)(rnd() % (i + 1)), t = p[i]; p[i] = p[j]; p[j] = t; }
        for (uint32_t i = 0; i < m; i++) l[p[i]].next = &l[p[(i + 1) % m]];
        long steps = m < 200000 ? 400000 : 2 * (long)m;
        if (steps > 3000000) steps = 3000000;
        for (uint32_t i = 0; i < (m < 200000 ? m : 200000); i++) at = at->next;
        double b[3];
        for (int k = 0; k < 3; k++) { double t = now(); for (long i = 0; i < steps; i++) at = at->next; b[k] = (now() - t) / steps; sink = (uint64_t)at; }
        qsort(b, 3, sizeof *b, up);
        printf("F\t%s\tload from %zu KB\t%.2f\tns\n", c, kb, b[1]);
    }
#ifdef __APPLE__
    printf("F\t%s\tcycles on fast cores\t%.4f\tshare\n", c, fast_share(0));
#endif
    free(p); free(l); free(z); free(mem);
    return 0;
}
int main(void) {
    struct sigaction g = {0};
    g.sa_handler = bad;
    sigaction(SIGILL, &g, 0); sigaction(SIGBUS, &g, 0); sigaction(SIGSEGV, &g, 0);
    pthread_t t;
    pthread_create(&t, 0, job, "P"); pthread_join(t, 0);
#ifdef __APPLE__
    /* a background thread alone still runs on fast cores (macOS 26.5); a background process does not */
    if (setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG)) return perror("setpriority"), 1;
    pthread_create(&t, 0, job, "E"); pthread_join(t, 0);
#endif
    return 0;
}
