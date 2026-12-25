/* qemu_rec: a QEMU plugin that writes down one call of a function: every instruction, every memory access, and what each instruction wrote.
   AI-assisted (Claude), human review required. MIT. Its analysis is elsewhere (santa/flow.c): this file only records.

   Arguments: entry=HEX  ret address and stack pointer are read at the call; call=N the call to record; out=FILE; base=HEX,count=N the code, four bytes an
   instruction; table=FILE eight bytes for each instruction: how many registers it writes, then their numbers (0-30 x, 31 sp, 32-63 v);
   128 as the number marks dc zva, which clears zva=N bytes without telling plugins, and is followed by the register with the address; cover=1 writes only the
   addresses of the instructions seen; after=1 goes on after the call and records who reads what it wrote; limit=N instructions at most.
   Needs a QEMU whose plugins can read registers and memory values (9.2 or later). The few declarations used are written out, so no header is needed. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef uint64_t id_t_;
typedef uint32_t meminfo;
typedef struct { uint8_t *data; unsigned len; } GByteArray;
typedef struct { char *data; unsigned len; } GArray;
typedef struct { void *handle; const char *name, *feature; } regdesc;
typedef struct { int type; union { uint8_t u8; uint16_t u16; uint32_t u32; uint64_t u64; struct { uint64_t low, high; } u128; } data; } memval;
struct tb; struct insn;
extern GByteArray *g_byte_array_new(void);
extern unsigned g_array_get_element_size(GArray *);
extern GByteArray *g_byte_array_set_size(GByteArray *, unsigned);
#ifndef API
#define API 7
#endif
#if API >= 7                                           /* QEMU 11.2: callbacks get the user's pointer last */
#define CPU_ARGS unsigned cpu, void *user
#define TB_ARGS struct tb *t, void *user
#define END_ARGS void *user
#define UNUSED (void)user
extern void qemu_plugin_register_vcpu_init_cb(id_t_, void (*)(CPU_ARGS), void *);
extern void qemu_plugin_register_vcpu_tb_trans_cb(id_t_, void (*)(TB_ARGS), void *);
#define NONE , 0
#else                                                  /* before: the plugin's number first */
#define CPU_ARGS id_t_ user, unsigned cpu
#define TB_ARGS id_t_ user, struct tb *t
#define END_ARGS id_t_ user, void *more
#define UNUSED (void)user
extern void qemu_plugin_register_vcpu_init_cb(id_t_, void (*)(CPU_ARGS));
extern void qemu_plugin_register_vcpu_tb_trans_cb(id_t_, void (*)(TB_ARGS));
#define NONE
#endif
extern void qemu_plugin_register_atexit_cb(id_t_, void (*)(END_ARGS), void *);
extern size_t qemu_plugin_tb_n_insns(const struct tb *);
extern struct insn *qemu_plugin_tb_get_insn(const struct tb *, size_t);
extern uint64_t qemu_plugin_insn_vaddr(const struct insn *);
extern void qemu_plugin_register_vcpu_insn_exec_cb(struct insn *, void (*)(unsigned, void *), int, void *);
extern void qemu_plugin_register_vcpu_mem_cb(struct insn *, void (*)(unsigned, meminfo, uint64_t, void *), int, int, void *);
/* the state, where translated code can test it without a call: outside the recorded call an instruction costs one comparison */
typedef struct { void *score; size_t offset; } u64ref;
extern void *qemu_plugin_scoreboard_new(size_t);
extern void qemu_plugin_u64_set(u64ref, unsigned, uint64_t);
extern void qemu_plugin_register_vcpu_insn_exec_cond_cb(struct insn *, void (*)(unsigned, void *), int, int, u64ref, uint64_t, void *);
static u64ref on;
extern bool qemu_plugin_mem_is_store(meminfo);
extern unsigned qemu_plugin_mem_size_shift(meminfo);
extern memval qemu_plugin_mem_get_value(meminfo);
extern bool qemu_plugin_read_memory_vaddr(uint64_t, GByteArray *, size_t);
extern GArray *qemu_plugin_get_registers(void);
extern int qemu_plugin_read_register(void *, GByteArray *);
__attribute__((visibility("default"))) int qemu_plugin_version = API;

enum { INSN = 1, READ, WRITE, REG, ENTRY, DONE, SEEN };
typedef struct { uint64_t a; uint32_t n; uint8_t tag, size, reg, pad; uint8_t v[16], old[16]; } rec;   /* 48 bytes */
static FILE *f;
static void *reg[64];
static int state, cover, after, regs_ok;              /* state: 0 before the call, 1 in it, 2 after it */
static uint64_t zva = 64, entry, base, count, calls, want = 1, limit = 20000000, node, ret, sp0;
static uint8_t *table, *seen;
static uint64_t last;
static GByteArray *buf;

/* a copy of the memory the program has used, by page: what was there before a store; and which bytes the call left written */
typedef struct page { uint64_t no; struct page *next; uint8_t b[4096]; uint8_t mine[512]; } page;
static page *pages[1 << 16];
static page *lastp;
static page *find(uint64_t a, int make) {
    uint64_t no = a >> 12;
    if (lastp && lastp->no == no) return lastp;
    page **h = &pages[(no * 11400714819323198485ull) >> 48], *p;
    for (p = *h; p; p = p->next) if (p->no == no) return lastp = p;
    if (!make) return 0;
    p = calloc(1, sizeof *p); p->no = no; p->next = *h; *h = p;
    g_byte_array_set_size(buf, 0);
    if (qemu_plugin_read_memory_vaddr(no << 12, buf, 4096) && buf->len >= 4096) memcpy(p->b, buf->data, 4096);
    lastp = p;
    return p;
}
static void snapshot(void) {                              /* at the call: what the pages used so far hold */
    for (size_t h = 0; h < 1 << 16; h++) for (page *p = pages[h]; p; p = p->next) {
        g_byte_array_set_size(buf, 0);
        if (qemu_plugin_read_memory_vaddr(p->no << 12, buf, 4096) && buf->len >= 4096) memcpy(p->b, buf->data, 4096);
    }
}
static int blank(const page *p, unsigned o, unsigned n) { for (unsigned i = 0; i < 4096; i++) if (p->b[i] && (i < o || i >= o + n)) return 0; return 1; }
static void put(rec *r) { fwrite_unlocked(r, sizeof *r, 1, f); }
static void finish(int code) { fclose(f); if (code >= 0) { fflush(stdout); _exit(code); } }
static int value(int k, uint8_t v[16]) {
    memset(v, 0, 16);
    if (!reg[k]) return 0;
    g_byte_array_set_size(buf, 0);
    qemu_plugin_read_register(reg[k], buf);
    memcpy(v, buf->data, buf->len < 16 ? buf->len : 16);
    return 1;
}
static uint64_t v64(int k) { uint8_t v[16]; value(k, v); uint64_t x; memcpy(&x, v, 8); return x; }

/* what the instruction before this one wrote */
static void wrote(void) {
    const uint8_t *t = table + 8 * last;
    for (int i = 0; i < (t[0] & 127) && i < 7; i++) { rec r = { .n = (uint32_t)(node - 1), .tag = REG, .reg = t[1 + i] }; value(t[1 + i], r.v); put(&r); }
}
static void store(uint64_t a, unsigned n, const uint8_t *v);
static void on_insn(unsigned cpu, void *u) {
    (void)cpu;
    uint64_t k = (uint64_t)(uintptr_t)u, pc = base + 4 * k;
    if (state == 2 || (!state && pc != entry)) return;
    if (!state) {
        if (++calls != want) return;
        state = 1; qemu_plugin_u64_set(on, cpu, 1); if (!cover) snapshot();
        ret = v64(30); sp0 = v64(31);
        if (!cover) for (int i = 0; i < 64; i++) { rec r = { .a = sp0, .tag = ENTRY, .reg = (uint8_t)i }; value(i, r.v); put(&r); }
    } else if (!cover) wrote();
    if (pc == ret && v64(31) == sp0) {
        rec r = { .a = sp0, .n = (uint32_t)node, .tag = DONE };
        state = 2; qemu_plugin_u64_set(on, cpu, 0);
        if (cover) fwrite(seen, 1, count, f); else put(&r);
        if (!after) finish(0);
        return;
    }
    if (node >= limit) { if (cover) fwrite(seen, 1, count, f); finish(0); }
    seen[k] = 1; last = k;
    if (!cover) { rec r = { .a = pc, .n = (uint32_t)node, .tag = INSN }; put(&r); }
    node++;
    if (!cover && table[8 * k] & 128) { static const uint8_t zero[16]; uint64_t a = v64(table[8 * k + 1]) & ~(zva - 1); for (uint64_t o = 0; o < zva; o += 16) store(a + o, 16, zero); }
}
static void on_mem(unsigned cpu, meminfo i, uint64_t a, void *u) {
    (void)cpu; (void)u;
    if (!state) { if (!lastp || lastp->no != a >> 12) find(a, 1); return; }
    unsigned n = 1u << qemu_plugin_mem_size_shift(i);
    int w = qemu_plugin_mem_is_store(i);
    if (n > 16) return;
    if (state == 2) {                                             /* later: a byte of ours that is read, or written over */
        for (unsigned k = 0; k < n; k++) {
            page *p = find(a + k, 0); unsigned o = (a + k) & 4095;
            if (!p || !(p->mine[o >> 3] >> (o & 7) & 1)) continue;
            p->mine[o >> 3] &= (uint8_t)~(1 << (o & 7));
            if (!w) { rec r = { .a = a + k, .tag = SEEN, .size = 1 }; put(&r); }
        }
        return;
    }
    memval m = qemu_plugin_mem_get_value(i);
    if (w) { store(a, n, (const uint8_t *)&m.data); return; }
    rec r = { .a = a, .n = (uint32_t)(node - 1), .tag = READ, .size = (uint8_t)n };
    memcpy(r.v, &m.data, n);
    find(a, 1); if ((a + n - 1) >> 12 != a >> 12) find(a + n - 1, 1);
    put(&r);
}
static void store(uint64_t a, unsigned n, const uint8_t *v) {
    rec r = { .a = a, .n = (uint32_t)(node - 1), .tag = WRITE, .size = (uint8_t)n };
    memcpy(r.v, v, n);
    page *before = find(a, 0), *p = find(a, 1), *q = ((a + n - 1) >> 12) != (a >> 12) ? find(a + n - 1, 1) : p;
    /* a page first seen in this very store: what was there is gone. If all the rest of it is zero it was a new page, of zeros; if not, say that it is not known */
    int known = before || blank(p, a & 4095, n);
    r.pad = !known;
    for (unsigned k = 0; k < n; k++) {
        unsigned o = (a + k) & 4095; page *x = (a + k) >> 12 == a >> 12 ? p : q;
        r.old[k] = before ? x->b[o] : 0; x->b[o] = v[k];
        x->mine[o >> 3] |= (uint8_t)(1 << (o & 7));
    }
    put(&r);
}
static void on_cpu(CPU_ARGS) {
    UNUSED;
    if (cpu || regs_ok) return;
    buf = g_byte_array_new();
    GArray *g = qemu_plugin_get_registers();
    for (unsigned i = 0; i < g->len; i++) {
        const regdesc *d = (const regdesc *)(void *)(g->data + (size_t)i * g_array_get_element_size(g));        /* the record grew a field in newer versions */
         int k; char e;
        if (sscanf(d->name, "x%d%c", &k, &e) == 1 && k >= 0 && k < 31) reg[k] = d->handle;
        else if (!strcmp(d->name, "sp")) reg[31] = d->handle;
        else if (sscanf(d->name, "v%d%c", &k, &e) == 1 && k >= 0 && k < 32) reg[32 + k] = d->handle;
    }
    regs_ok = 1;
    if (!reg[0] || !reg[31] || !reg[32]) { fputs("qemu_rec: this QEMU gives no registers to plugins\n", stderr); _exit(97); }
}
static void on_tb(TB_ARGS) {
    UNUSED;
    size_t n = qemu_plugin_tb_n_insns(t);
    for (size_t i = 0; i < n; i++) {
        struct insn *x = qemu_plugin_tb_get_insn(t, i);
        uint64_t k = (qemu_plugin_insn_vaddr(x) - base) / 4;
        if (qemu_plugin_insn_vaddr(x) < base || k >= count) continue;
        if (base + 4 * k == entry) qemu_plugin_register_vcpu_insn_exec_cb(x, on_insn, 1, (void *)(uintptr_t)k);
        else qemu_plugin_register_vcpu_insn_exec_cond_cb(x, on_insn, 1, 2, on, 1, (void *)(uintptr_t)k);              /* 2: equal */
        if (!cover) qemu_plugin_register_vcpu_mem_cb(x, on_mem, 0, 3, 0);
    }
}
static void on_exit_(END_ARGS) {
#if API < 7
    (void)more;
#endif
    UNUSED; if (state < 2 && cover) fwrite(seen, 1, count, f); finish(-1); }
__attribute__((visibility("default"))) int qemu_plugin_install(id_t_ id, const void *info, int argc, char **argv) {
    (void)info;
    const char *out = 0, *tab = 0;
    for (int i = 0; i < argc; i++) {
        char *v = strchr(argv[i], '='); if (!v) return 1; *v++ = 0;
        if (!strcmp(argv[i], "zva")) zva = strtoull(v, 0, 10); else if (!strcmp(argv[i], "entry")) entry = strtoull(v, 0, 16); else if (!strcmp(argv[i], "base")) base = strtoull(v, 0, 16);
        else if (!strcmp(argv[i], "count")) count = strtoull(v, 0, 10); else if (!strcmp(argv[i], "call")) want = strtoull(v, 0, 10);
        else if (!strcmp(argv[i], "limit")) limit = strtoull(v, 0, 10); else if (!strcmp(argv[i], "out")) out = strdup(v);
        else if (!strcmp(argv[i], "table")) tab = strdup(v); else if (!strcmp(argv[i], "cover")) cover = atoi(v); else if (!strcmp(argv[i], "after")) after = atoi(v);
    }
    if (!out || !count || !(f = fopen(out, "wb"))) return 1;
    setvbuf(f, 0, _IOFBF, 1 << 20);
    on.score = qemu_plugin_scoreboard_new(8);
    seen = calloc(count, 1); table = calloc(count, 8);
    if (tab) { FILE *t = fopen(tab, "rb"); if (!t || fread(table, 8, count, t) != count) return 1; fclose(t); }
    qemu_plugin_register_vcpu_init_cb(id, on_cpu NONE);
    qemu_plugin_register_vcpu_tb_trans_cb(id, on_tb NONE);
    qemu_plugin_register_atexit_cb(id, on_exit_, 0);
    return 0;
}
