/* hot_rec: the recorder of `santa hot`, a library loaded into the measured program (LD_PRELOAD, DYLD_INSERT_LIBRARIES).
   AI-assisted (Claude), human review required. MIT.
   It samples the program from inside, so it needs no rights beyond the program's own: no root, no perf, no debugger.
   Linux: a CPU-time timer sends SIGPROF to the running thread; the handler notes the program counter and the callers.
   macOS: one thread stops each other thread for a moment, reads its registers, and notes them if the thread was running.
   Written at exit to $SANTA_HOT_OUT.<pid>: lines "image <base> <path>", "time <wall ns> <cpu ns>", "s <count> <pc> <caller>..." */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#else
#include <link.h>
#include <sys/uio.h>
#include <ucontext.h>
#endif
#define DEPTH 24
#define CAP (1u << 20)
typedef struct { uintptr_t pc[DEPTH]; } rec;
static rec *R;
static atomic_uint nrec;
static atomic_int on;
static char out[1024];
static uint64_t t0, c0;
static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec; }
static uint64_t cpu(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return ((uint64_t)r.ru_utime.tv_sec + (uint64_t)r.ru_stime.tv_sec) * 1000000000u + ((uint64_t)r.ru_utime.tv_usec + (uint64_t)r.ru_stime.tv_usec) * 1000u; }

/* two words at a, without a fault when a is no address */
static int peek(uintptr_t a, uintptr_t w[2]) {
#ifdef __APPLE__
    mach_vm_size_t n = 0;
    return mach_vm_read_overwrite(mach_task_self(), a, 16, (mach_vm_address_t)w, &n) == KERN_SUCCESS && n == 16;
#else
    struct iovec l = { w, 16 }, r = { (void *)a, 16 };
    return process_vm_readv(getpid(), &l, 1, &r, 1, 0) == 16;
#endif
}
static uintptr_t strip(uintptr_t p) { return p & 0x7fffffffffffull; }   /* without the pointer authentication bits */
static void note(uintptr_t pc, uintptr_t fp, uintptr_t sp) {
    unsigned k = atomic_fetch_add(&nrec, 1);
    if (k >= CAP) return;
    rec *r = R + k;
    int d = 1;
    uintptr_t w[2];
    for (uintptr_t low = sp; d < DEPTH - 1 && fp >= low && fp < sp + (64u << 20) && !(fp & 7) && peek(fp, w) && w[1]; d++) {
        r->pc[d] = strip(w[1]);
        if (w[0] <= fp) { d++; break; }
        low = fp; fp = w[0];
    }
    r->pc[0] = pc;
}

#ifdef __APPLE__
static void *sampler(void *us_) {
    long us = (long)(intptr_t)us_;
    mach_port_t me = mach_thread_self();
    pthread_setname_np("santa hot");
    uint64_t next = now(), z = 88172645463325252ull;
    while (atomic_load(&on)) {
        z ^= z << 13; z ^= z >> 7; z ^= z << 17;                        /* uneven steps: no beat with a loop of the program */
        next += (uint64_t)us * 500 + z % ((uint64_t)us * 1000);
        uint64_t t = now();
        if (next > t) { struct timespec s = { 0, (long)(next - t) }; nanosleep(&s, 0); } else next = t;
        thread_act_array_t th; mach_msg_type_number_t n;
        if (task_threads(mach_task_self(), &th, &n)) break;
        for (mach_msg_type_number_t i = 0; i < n; i++) {
            if (th[i] != me) {
                thread_basic_info_data_t b; mach_msg_type_number_t bn = THREAD_BASIC_INFO_COUNT;
                if (!thread_info(th[i], THREAD_BASIC_INFO, (thread_info_t)&b, &bn) && b.run_state == TH_STATE_RUNNING && !(b.flags & TH_FLAGS_IDLE) && !thread_suspend(th[i])) {
#if defined __arm64__
                    arm_thread_state64_t s; mach_msg_type_number_t sn = ARM_THREAD_STATE64_COUNT;
                    if (!thread_get_state(th[i], ARM_THREAD_STATE64, (thread_state_t)&s, &sn))
                        note(strip((uintptr_t)arm_thread_state64_get_pc(s)), (uintptr_t)arm_thread_state64_get_fp(s), (uintptr_t)arm_thread_state64_get_sp(s));
#else
                    x86_thread_state64_t s; mach_msg_type_number_t sn = x86_THREAD_STATE64_COUNT;
                    if (!thread_get_state(th[i], x86_THREAD_STATE64, (thread_state_t)&s, &sn)) note(s.__rip, s.__rbp, s.__rsp);
#endif
                    thread_resume(th[i]);
                }
            }
            mach_port_deallocate(mach_task_self(), th[i]);
        }
        vm_deallocate(mach_task_self(), (vm_address_t)th, n * sizeof *th);
    }
    return 0;
}
static pthread_t samp;
static void start(long us) { pthread_create(&samp, 0, sampler, (void *)(intptr_t)us); }
static void stop(void) { pthread_join(samp, 0); }
static void images(FILE *f) {
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
        fprintf(f, "image %lx %lx %s\n", (unsigned long)_dyld_get_image_header(i), (unsigned long)_dyld_get_image_vmaddr_slide(i), _dyld_get_image_name(i));
}
#else
static void tick(int sig, siginfo_t *si, void *u_) {
    (void)sig; (void)si;
    int e = errno;
    ucontext_t *u = u_;
#if defined __aarch64__
    if (atomic_load(&on)) note(u->uc_mcontext.pc, u->uc_mcontext.regs[29], u->uc_mcontext.sp);
#else
    if (atomic_load(&on)) note((uintptr_t)u->uc_mcontext.gregs[REG_RIP], (uintptr_t)u->uc_mcontext.gregs[REG_RBP], (uintptr_t)u->uc_mcontext.gregs[REG_RSP]);
#endif
    errno = e;
}
static void start(long us) {
    struct sigaction a; memset(&a, 0, sizeof a);
    a.sa_sigaction = tick; a.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &a, 0);
    struct itimerval v = { { 0, us }, { 0, us } };
    setitimer(ITIMER_PROF, &v, 0);
}
static void stop(void) { struct itimerval v; memset(&v, 0, sizeof v); setitimer(ITIMER_PROF, &v, 0); }
static int each(struct dl_phdr_info *i, size_t n, void *f) {
    (void)n;
    char p[1024];
    const char *name = i->dlpi_name;
    if (!name[0]) { ssize_t k = readlink("/proc/self/exe", p, sizeof p - 1); p[k > 0 ? k : 0] = 0; name = p; }
    uintptr_t lo = 0;
    for (int k = 0; k < i->dlpi_phnum; k++) if (i->dlpi_phdr[k].p_type == PT_LOAD) { lo = i->dlpi_phdr[k].p_vaddr; break; }
    static int first = 1;
    if (first || i->dlpi_name[0]) fprintf(f, "image %lx %lx %s\n", (unsigned long)(i->dlpi_addr + lo), (unsigned long)i->dlpi_addr, name);
    first = 0;
    return 0;
}
static void images(FILE *f) { dl_iterate_phdr(each, f); }
#endif

static void done(void) {
    if (!atomic_exchange(&on, 0)) return;
    uint64_t wall = now() - t0, c = cpu() - c0;
    stop();
    char name[1100];
    snprintf(name, sizeof name, "%s.%d", out, (int)getpid());
    FILE *f = fopen(name, "w");
    if (!f) return;
    unsigned n = atomic_load(&nrec);
    fprintf(f, "time %llu %llu\nsamples %u %u\n", (unsigned long long)wall, (unsigned long long)c, n < CAP ? n : CAP, n < CAP ? 0 : n - CAP);
    images(f);
    for (unsigned i = 0; i < n && i < CAP; i++) {
        fputs("s", f);
        for (int d = 0; d < DEPTH && R[i].pc[d]; d++) fprintf(f, " %lx", (unsigned long)R[i].pc[d]);
        fputs("\n", f);
    }
    fclose(f);
}
static void child(void) { atomic_store(&on, 0); }                       /* a fork: the timers and the sampler stay with the parent */
__attribute__((constructor)) static void begin(void) {
    const char *o = getenv("SANTA_HOT_OUT"), *u = getenv("SANTA_HOT_US");
    if (!o || strlen(o) > 1000) return;
    strcpy(out, o);
    R = mmap(0, CAP * sizeof *R, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (R == MAP_FAILED) return;
    t0 = now(); c0 = cpu();
    atomic_store(&on, 1);
    pthread_atfork(0, 0, child);
    atexit(done);
    start(u ? atol(u) : 1000);
}
__attribute__((destructor)) static void end(void) { done(); }
