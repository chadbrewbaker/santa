/* mac_ioreport: bytes the processor clusters and the GPU moved to and from memory while a command ran, as one line of JSON after the
   command's own output. AI-assisted (Claude), human review required. MIT.
   Reads "AMC Stats" (the memory controller) through IOReport, an undocumented library of macOS, before and after. No root, writes nothing. */
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <spawn.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
extern char **environ;
static void text(CFStringRef s, char *b, long n) { b[0] = 0; if (s && CFGetTypeID(s) == CFStringGetTypeID()) CFStringGetCString(s, b, n, kCFStringEncodingUTF8); }
int main(int argc, char **argv) {
    if (argc < 2) { fputs("usage: mac_ioreport CMD ARGS...\n", stderr); return 2; }
    void *io = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
    if (!io) { puts("{\"error\": \"no IOReport\"}"); return 1; }
    CFMutableDictionaryRef (*channels)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t) = dlsym(io, "IOReportCopyChannelsInGroup");
    void *(*subscribe)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef) = dlsym(io, "IOReportCreateSubscription");
    CFDictionaryRef (*sample)(void *, CFMutableDictionaryRef, CFTypeRef) = dlsym(io, "IOReportCreateSamples");
    CFDictionaryRef (*delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef) = dlsym(io, "IOReportCreateSamplesDelta");
    CFStringRef (*name)(CFDictionaryRef) = dlsym(io, "IOReportChannelGetChannelName");
    long (*value)(CFDictionaryRef, int) = dlsym(io, "IOReportSimpleGetIntegerValue");
    if (!channels || !subscribe || !sample || !delta || !name || !value) { puts("{\"error\": \"IOReport changed\"}"); return 1; }
    CFMutableDictionaryRef ch = channels(CFSTR("AMC Stats"), 0, 0, 0, 0), sub = 0;
    void *s = ch ? subscribe(0, ch, &sub, 0, 0) : 0;
    if (!s) { puts("{\"error\": \"no memory controller counters\"}"); return 1; }
    struct timespec a, b;
    pid_t p; int st = 0;
    CFDictionaryRef x = sample(s, sub, 0);
    clock_gettime(CLOCK_MONOTONIC, &a);
    if (posix_spawnp(&p, argv[1], 0, 0, argv + 1, environ)) { fprintf(stderr, "cannot run %s\n", argv[1]); return 127; }
    waitpid(p, &st, 0);
    clock_gettime(CLOCK_MONOTONIC, &b);
    CFDictionaryRef d = delta(x, sample(s, sub, 0), 0);
    CFArrayRef r = CFDictionaryGetValue(d, CFSTR("IOReportChannels"));
    double v[4] = { 0 };                                        /* cpu read, cpu write, gpu read, gpu write: "DCS" is what reached the memory chips */
    for (long i = 0; r && i < CFArrayGetCount(r); i++) {
        CFDictionaryRef c = CFArrayGetValueAtIndex(r, i);
        char n[200]; text(name(c), n, sizeof n);
        int w = strstr(n, "DCS WR") != 0;
        if (!w && !strstr(n, "DCS RD")) continue;
        if (strstr(n, "CPU")) v[w] += (double)value(c, 0);
        else if (strstr(n, "GFX DCS")) v[2 + w] += (double)value(c, 0);
    }
    printf("\n{\"wall\": %.6f, \"status\": %d, \"cpu_read\": %.0f, \"cpu_write\": %.0f, \"gpu_read\": %.0f, \"gpu_write\": %.0f}\n",
           (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9, st, v[0], v[1], v[2], v[3]);
    return 0;
}
