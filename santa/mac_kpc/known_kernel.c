/* A call whose counts are known, to check the counters against. AI-assisted (Claude), human review required. MIT.
   1,000,000 branches on random bits (about 500,000 mispredicted), then 200,000 dependent loads from 200,000 different lines of 64 MB in
   random order (each misses the first-level cache), then 1,000,000 atomic additions.
   Measured on an M2 Ultra, 2026-12-23: BRANCH_COND_MISPRED_NONSPEC 500,082, L1D_CACHE_MISS_LD_NONSPEC 200,008, INST_ALL 12,298,971 where the machine
   code comes to about 12,300,000. ATOMIC_OR_EXCLUSIVE_SUCC and _FAIL read 0 although the additions run: do not rely on those two events here. */
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
typedef struct { uint64_t next, pad[15]; } line;
static line *m;
static uint64_t s = 88172645463325252ull, at;
static _Atomic uint64_t total;
static inline uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
void setup(void) {
    enum { L = 1 << 19 };
    m = aligned_alloc(128, L * sizeof *m);
    uint32_t *p = malloc(L * sizeof *p);
    for (uint32_t i = 0; i < L; i++) p[i] = i;
    for (uint32_t i = L - 1; i; i--) { uint32_t j = (uint32_t)(rnd() % (i + 1)), t = p[i]; p[i] = p[j]; p[j] = t; }
    for (uint32_t i = 0; i < L; i++) m[p[i]].next = p[(i + 1) % L];
    free(p);
}
uint64_t kernel(void) {
    uint64_t a = 0;
    for (int i = 0; i < 1000000; i++) if (rnd() & 1024) { a++; __asm__ volatile("" : "+r"(a)); }
    for (int i = 0; i < 200000; i++) at = m[at].next;
    for (int i = 0; i < 1000000; i++) atomic_fetch_add_explicit(&total, 1, memory_order_relaxed);
    return a + at;
}
