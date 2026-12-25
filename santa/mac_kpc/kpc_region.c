/* kpc_region: exact counts of processor events around one call, on a Mac with Apple silicon.
   AI-assisted (Claude), human review required. MIT.

       sudo ./kpc_region KERNEL.dylib EVENTS|all OUT.json [REPS]

   KERNEL.dylib exports void setup(void) and uint64_t kernel(void). The counters are set up through kperf, a private framework of macOS,
   which wants root. What root is used for, and nothing else:
     1. ask for all counters, choose up to 8 events, start counting        (kpc_force_all_ctrs_set, kpc_set_config, kpc_set_counting)
     2. at the end, put back what was there                               (the same calls)
   In between a child process gives root up for good (it becomes the user who typed sudo) BEFORE it loads KERNEL.dylib or opens a file.
   If it cannot give root up, it stops. (With --keep-root the kernel still runs as you, but the process may become root again between two
   calls, to read the counters: only for code you trust, and only if the ordinary way fails.) Nothing is installed and no setting outlives the program. */
#include <dlfcn.h>
#include <errno.h>
#include <grp.h>
#include <pthread.h>
#include <pwd.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>
#define FW "/System/Library/PrivateFrameworks/"
#define MAXC 32
static int (*force_get)(int *), (*force_set)(int), (*set_counting)(uint32_t), (*set_thread_counting)(uint32_t), (*set_config)(uint32_t, void *), (*get_thread)(uint32_t, uint32_t, void *);
static int (*kreset)(void), (*bless)(int);                       /* root names the one process that may read the counters without being root */
static uint32_t (*get_counting)(void);
static int keep;                                /* --keep-root: see give_up_root */
static uid_t me;
static int (*db_create)(const char *, void **), (*db_count)(void *, size_t *), (*db_events)(void *, void **, size_t), (*db_event)(void *, const char *, void **), (*ev_name)(void *, const char **);
static int (*cfg_create)(void *, void **), (*cfg_force)(void *), (*cfg_add)(void *, void **, uint32_t, uint32_t *), (*cfg_classes)(void *, uint32_t *), (*cfg_nmap)(void *, size_t *), (*cfg_map)(void *, size_t *, size_t), (*cfg_kpc)(void *, void *, size_t);
static void (*cfg_free)(void *);
static int old_force;
static uint32_t old_counting;
static void *need(void *h, const char *n) { void *p = h ? dlsym(h, n) : 0; if (!p) { fprintf(stderr, "kpc_region: this macOS has no %s\n", n); exit(3); } return p; }
static void load(void) {
    void *k = dlopen(FW "kperf.framework/kperf", RTLD_LAZY), *d = dlopen(FW "kperfdata.framework/kperfdata", RTLD_LAZY);
    force_get = need(k, "kpc_force_all_ctrs_get"); force_set = need(k, "kpc_force_all_ctrs_set"); set_counting = need(k, "kpc_set_counting"); get_counting = need(k, "kpc_get_counting");
    set_thread_counting = need(k, "kpc_set_thread_counting"); set_config = need(k, "kpc_set_config"); get_thread = need(k, "kpc_get_thread_counters");
    bless = need(k, "kperf_bless_set"); kreset = need(k, "kperf_reset");
    db_create = need(d, "kpep_db_create"); db_count = need(d, "kpep_db_events_count"); db_events = need(d, "kpep_db_events"); db_event = need(d, "kpep_db_event"); ev_name = need(d, "kpep_event_name");
    cfg_create = need(d, "kpep_config_create"); cfg_force = need(d, "kpep_config_force_counters"); cfg_add = need(d, "kpep_config_add_event"); cfg_classes = need(d, "kpep_config_kpc_classes");
    cfg_nmap = need(d, "kpep_config_kpc_count"); cfg_map = need(d, "kpep_config_kpc_map"); cfg_kpc = need(d, "kpep_config_kpc"); cfg_free = need(d, "kpep_config_free");
}
/* The process that first changes a counter owns them all until it ends, and another one then gets EBUSY. So the parent never touches them: every change
   happens in a child that ends right after. macOS's own background tracer (tailspind) gives them up when asked, and is told when they are free again. */
static int in_child(int (*f)(void)) {
    pid_t p = fork();
    if (!p) _exit(f());
    int st = 0; while (waitpid(p, &st, 0) < 0 && errno == EINTR) { }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
static int back(void) { set_thread_counting(0); set_counting(old_counting); int r = force_set(old_force); bless(getpid()); bless(-1); return r != 0; }    /* named and unnamed again: that is what hands the counters back to tailspind */
static int reset(void) { return kreset(); }
static int mine(char *who, size_t n) { who[0] = 0; int st = 0; size_t z = sizeof st; sysctlbyname("ktrace.configured_by", who, &n, 0, 0); sysctlbyname("ktrace.state", &st, &z, 0, 0); return st == 1 && !strncmp(who, "kpc_region", 10); }
/* at the end: are they really back? */
static int handed_back(void) {
    char who[128];
    for (int i = 0; i < 20 && mine(who, sizeof who); i++) { if (i == 5) in_child(reset); usleep(100000); }
    if (mine(who, sizeof who)) { fputs("kpc_region: macOS still lists this program as the owner of the counters, so its own background tracer is off.\n  Any recording with Instruments hands them back, for example: santa native counters -- sleep 1. So does a restart.\n", stderr); return 1; }
    printf("after: the counters are back with %s\n", who[0] ? who : "nobody");
    return 0;
}
static void put_back(void) { in_child(back); }
static int try_it(void) { if (!force_set(1)) return 0; return errno == EBUSY ? 5 : 6; }
static void on_signal(int s) { put_back(); signal(s, SIG_DFL); raise(s); }
static int give_up_root(uid_t u, gid_t g, const char *name) {
    if (keep) return initgroups(name, (int)g) || setegid(g) || seteuid(u) ? -1 : 0;      /* asked for: the kernel runs as the user, but could take root back */
    if (setgid(g) || initgroups(name, (int)g) || setuid(u)) return -1;
    return getuid() != u || geteuid() != u || !setuid(0) ? -1 : 0;      /* and there is no way back */
}
static int reading(uint64_t *v) {
    if (keep && seteuid(0)) return -1;
    int r = get_thread(0, MAXC, v), e = errno;
    if (keep && seteuid(me)) _exit(6);
    errno = e;
    return r;
}
static int by_value(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }

/* one group of events, in a child: set up as root, then become the user, load the kernel, count */
static int group(void *db, char **ev, int n, const char *lib, FILE *res, int reps, uid_t u, gid_t g, const char *name) {
    fflush(res);
    pid_t p = fork();
    if (p) { int st; waitpid(p, &st, 0); return WIFEXITED(st) ? WEXITSTATUS(st) : 1; }
    void *cfg = 0, *e = 0; uint32_t err = 0, classes = 0; size_t map[MAXC] = { 0 }, words = 0; uint64_t regs[MAXC] = { 0 };
    int taken = 0;
    if (cfg_create(db, &cfg) || cfg_force(cfg)) { fputs("kpc_region: kperfdata cannot make a configuration\n", stderr); _exit(4); }
    for (int i = 0; i < n; i++) if (db_event(db, ev[i], &e) || cfg_add(cfg, &e, 1, &err)) break; else taken++;      /* 1: count the program, not the kernel */
    if (taken < n) _exit(100 + taken);                                 /* they do not fit together: the caller tries fewer */
    if (cfg_classes(cfg, &classes) || cfg_nmap(cfg, &words) || cfg_map(cfg, map, sizeof map) || cfg_kpc(cfg, regs, sizeof regs)) { fputs("kpc_region: kperfdata cannot turn the events into settings\n", stderr); _exit(4); }
    const char *step = bless(getpid()) ? "kperf_bless_set" : force_set(1) ? "kpc_force_all_ctrs_set" : words && set_config(classes, regs) ? "kpc_set_config" : set_counting(classes) ? "kpc_set_counting" :
                       set_thread_counting(classes) ? "kpc_set_thread_counting" : 0;
    if (step) { fprintf(stderr, "kpc_region: %s failed: %s (errno %d)\n", step, strerror(errno), errno); _exit(5); }
    if (give_up_root(u, g, name)) { fputs("kpc_region: cannot give up root, so nothing is run\n", stderr); _exit(6); }
    uint64_t a[MAXC] = { 0 }, b[MAXC];
    if (reading(a)) { 
        int e = errno, own = 0; size_t z = sizeof own; sysctlbyname("ktrace.owning_pid", &own, &z, 0, 0);
        fprintf(stderr, "kpc_region: no reading after giving up root (%s; this is process %d, the counters belong to %d); not going on as root\n", strerror(e), getpid(), own); _exit(7); }
    void *h = dlopen(lib, RTLD_NOW);
    void (*setup)(void) = h ? dlsym(h, "setup") : 0; uint64_t (*kernel)(void) = h ? dlsym(h, "kernel") : 0;
    if (!kernel) { fprintf(stderr, "kpc_region: %s\n", h ? "the library has no kernel()" : dlerror()); _exit(8); }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);     /* a performance core */
    if (setup) setup();
    volatile uint64_t sink = kernel();
    uint64_t *v = calloc((size_t)reps * (size_t)(n + 1), 8), none[MAXC], cost[MAXC];
    memset(cost, 255, sizeof cost);
    for (int r = 0; r < 100; r++) { reading(a); reading(none); for (int i = 0; i < MAXC; i++) if (none[i] - a[i] < cost[i]) cost[i] = none[i] - a[i]; }
    for (int r = 0; r < reps; r++) {
        reading(a); sink += kernel(); reading(b);
        for (int i = 0; i < n; i++) { uint64_t d = b[map[i]] - a[map[i]], c = cost[map[i]]; v[(size_t)i * (size_t)reps + (size_t)r] = d > c ? d - c : 0; }
    }
    for (int i = 0; i < n; i++) {
        uint64_t *x = v + (size_t)i * (size_t)reps; qsort(x, (size_t)reps, 8, by_value);
        fprintf(res, "  \"%s\": [%llu, %llu, %llu],\n", ev[i], x[0], x[reps / 2], x[reps - 1]);
        printf("  %-34s %16llu   (least %llu, most %llu)\n", ev[i], x[reps / 2], x[0], x[reps - 1]);
    }
    fflush(res); fflush(stdout);
    _exit(0);
}

int main(int c, char **v) {
    if (c > 1 && !strcmp(v[1], "--keep-root")) { keep = 1; v++; c--; }
    if (c < 4) { fputs("usage: sudo kpc_region [--keep-root] KERNEL.dylib EVENTS|all OUT.json [REPS]\n", stderr); return 2; }
    const char *su = getenv("SUDO_UID"), *sg = getenv("SUDO_GID");
    if (geteuid()) { fputs("kpc_region: needs sudo\n", stderr); return 1; }
    uid_t u = su ? (uid_t)strtoul(su, 0, 10) : 0; gid_t g = sg ? (gid_t)strtoul(sg, 0, 10) : 0;
    struct passwd *pw = u ? getpwuid(u) : 0;
    if (!pw) { fputs("kpc_region: run it with sudo from your own account, so that it can give root up again\n", stderr); return 1; }
    me = u;
    char name[256]; snprintf(name, sizeof name, "%s", pw->pw_name);
    int reps = c > 4 ? atoi(v[4]) : 21; if (reps < 3) reps = 3; if (reps > 10001) reps = 10001;
    /* the result file is opened as the user, so root never follows a link somewhere else */
    if (setegid(g) || seteuid(u)) return 1;
    FILE *res = fopen(v[3], "w");
    if (seteuid(0) || setegid(0)) return 1;
    if (!res) { perror(v[3]); return 1; }
    load();
    void *db = 0; if (db_create(0, &db)) { fputs("kpc_region: no event list for this chip in /usr/share/kpep\n", stderr); return 3; }
    char *ev[256]; int n = 0;
    if (!strcmp(v[2], "all")) {
        size_t k = 0; db_count(db, &k); void **es = calloc(k, sizeof *es); db_events(db, es, k * sizeof *es);
        for (size_t i = 0; i < k && n < 256; i++) { const char *s = 0; ev_name(es[i], &s); if (s && strncmp(s, "FIXED", 5)) ev[n++] = strdup(s); }
    } else for (char *s = strtok(strdup(v[2]), ","); s && n < 256; s = strtok(0, ",")) ev[n++] = s;
    if (force_get(&old_force)) old_force = 0;
    /* counting alone does not mean that somebody else is at work: macOS counts in the background too. A real owner makes the first change fail. */
    old_counting = get_counting();
    char who[128] = "?"; size_t wn = sizeof who; sysctlbyname("ktrace.configured_by", who, &wn, 0, 0);
    printf("before: counting classes 0x%x, all counters %s, last set up by %s\n", old_counting, old_force ? "taken" : "free", who); fflush(stdout);
    int t = in_child(try_it);
    if (t) {
        fprintf(stderr, t == 5 ? "kpc_region: %s owns the counters and does not give them up: close it first\n" : "kpc_region: root may not set the counters here (%s had them last)\n", who);
        return 5;
    }
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    fprintf(res, "{\n"); int bad = 0;
    printf("%s, median of %d calls:\n", v[1], reps); fflush(stdout);
    for (int i = 0; i < n;) {
        char *some[8] = { "FIXED_CYCLES", "FIXED_INSTRUCTIONS" }; int first = i == 0 ? 2 : 0, k = n - i < 6 ? n - i : 6, r;
        for (;;) {
            for (int j = 0; j < k; j++) some[first + j] = ev[i + j];
            r = group(db, some, first + k, v[1], res, reps, u, g, name);
            put_back();
            if (r < 100 || k == 1) break;
            k = r - 100 - first > 0 && r - 100 - first < k ? r - 100 - first : k - 1;       /* some events only fit certain counters */
        }
        if (r >= 100) printf("  %-34s not on this chip\n", ev[i]); else if (r) { bad = r; break; }
        i += k;
    }
    put_back();
    fprintf(res, "  \"kernel\": \"%s\", \"reps\": %d, \"complete\": %s\n}\n", v[1], reps, bad ? "false" : "true");
    fclose(res);
    if (!bad) printf("Written to %s\n", v[3]);
    int left = handed_back();
    return bad ? bad : left;
}
