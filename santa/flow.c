/* flow: who needs whom in a recorded call. Reads what a recorder wrote (santa/qemu_rec.c) and the table of what each instruction reads and writes,
   and answers with arrays. AI-assisted (Claude), human review required. MIT.
   The same rules as finish() in santa/waste.py, which stays the reference (tests/test_qtrace.py holds the two together):
   a result equal to one of the inputs is a copy of it; a store of the value already there is no store (plain mode); a value put away in memory and
   fetched again is the same value (values mode).

       flow RECORDING TABLE OUT base-hex values(0|1|2: values, and copies are not seen through)
   TABLE: 32 bytes for each instruction: flags, number read, number written, bytes of one register of a plain load or store (or 0), then up to 14 numbers read (one of them may be FLAGS, 64) and up to 14 written.
   OUT: sections, each  name[8] count(u64) data. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { INSN = 1, READ, WRITE, REG, ENTRY, DONE, SEEN };
enum { STORE = 1, LOAD = 2 };
enum { FLAGS = 64, NREG = 128, MEM = 255 };
typedef struct { uint64_t a; uint32_t n; uint8_t tag, size, reg, pad; uint8_t v[16], old[16]; } rec;
typedef struct { uint8_t flags, nr, nw, elem, r[14], w[14]; } ins;
typedef struct { void *p; size_t n, cap, el; } vec;
static void *add(vec *v, const void *x) { if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 1024; v->p = realloc(v->p, v->cap * v->el); if (!v->p) { fputs("flow: out of memory\n", stderr); exit(3); } } void *d = (char *)v->p + v->el * v->n++; memcpy(d, x, v->el); return d; }
static void addi(vec *v, int32_t x) { add(v, &x); }
typedef struct page { uint64_t no; struct page *next; int32_t def[4096]; int32_t src[4096], by[4096]; uint8_t len[4096]; } page;
static page *pages[1 << 14], *lastp;
static page *find(uint64_t a, int make) {
    uint64_t no = a >> 12;
    if (lastp && lastp->no == no) return lastp;
    page **h = &pages[(no * 11400714819323198485ull) >> 50], *p;
    for (p = *h; p; p = p->next) if (p->no == no) return lastp = p;
    if (!make) return 0;
    if (!(p = malloc(sizeof *p))) { fputs("flow: out of memory\n", stderr); exit(3); }
    p->no = no; memset(p->def, 255, sizeof p->def); memset(p->len, 0, sizeof p->len); p->next = *h; *h = p;
    return lastp = p;
}
static int32_t def(uint64_t a) { page *p = find(a, 0); return p ? p->def[a & 4095] : -1; }
static int kind(int r) { return r < 31 ? 0 : r == 31 ? 1 : r < 64 ? 2 : 3; }
typedef struct { uint8_t reg, pad[3]; int32_t node; uint8_t v[16]; } viarec;             /* 24 bytes */
typedef struct { uint64_t a; int32_t node; uint32_t size; } acc;                          /* 16 */
static void out(FILE *f, const char *name, const vec *v) { char b[8] = { 0 }; memcpy(b, name, strlen(name) < 8 ? strlen(name) : 8); uint64_t n = v->n; fwrite(b, 8, 1, f); fwrite(&n, 8, 1, f); fwrite(v->p, v->el, v->n, f); }
/* by_register() in waste.py: accesses cut the way the registers are, not the way the emulator does it */
static int cut(rec *m, int nm, unsigned e) {
    unsigned size = 0; int whole = 1;
    for (int i = 0; i < nm; i++) { size += m[i].size; whole &= m[i].size == e; if (i && (m[i].tag != m[0].tag || m[i - 1].a + m[i - 1].size != m[i].a)) return nm; }
    if (!nm || whole || size % e || size > 64) return nm;
    uint8_t v[64], old[64]; unsigned o = 0; rec x = m[0]; int unknown = 0;
    for (int i = 0; i < nm; i++) { memcpy(v + o, m[i].v, m[i].size); memcpy(old + o, m[i].old, m[i].size); o += m[i].size; unknown |= m[i].pad; }
    nm = (int)(size / e);
    for (int i = 0; i < nm; i++) { m[i] = x; m[i].a = x.a + (unsigned)i * e; m[i].size = (uint8_t)e; m[i].pad = (uint8_t)unknown; memset(m[i].v, 0, 16); memcpy(m[i].v, v + (unsigned)i * e, e); memcpy(m[i].old, old + (unsigned)i * e, e); }
    return nm;
}
int main(int c, char **v) {
    if (c < 6) { fputs("usage: flow RECORDING TABLE OUT base values\n", stderr); return 2; }
    FILE *f = fopen(v[1], "rb"), *t = fopen(v[2], "rb");
    if (!f || !t) { perror("flow"); return 1; }
    setvbuf(f, 0, _IOFBF, 1 << 20);
    fseek(t, 0, SEEK_END); size_t nt = (size_t)ftell(t) / sizeof(ins); rewind(t);
    ins *tab = malloc((nt + 1) * sizeof *tab); if (fread(tab, sizeof *tab, nt, t) != nt) return 1;
    uint64_t base = strtoull(v[4], 0, 16); int values = atoi(v[5]);
    vec pc = { .el = 8 }, doff = { .el = 4 }, dep = { .el = 4 }, voff = { .el = 4 }, via = { .el = 24 }, woff = { .el = 4 }, val = { .el = 24 }, copy = { .el = 4 }, same = { .el = 4 }, ld = { .el = 16 }, st = { .el = 16 }, ret = { .el = 4 }, aft = { .el = 4 }, wrote = { .el = 16 }, end = { .el = 8 };
    int32_t rd[NREG]; memset(rd, 255, sizeof rd);
    uint8_t rv[64][16] = { { 0 } };
    static rec m[512]; rec r; int nm = 0, done = 0; uint64_t sp = 0;
    struct { uint8_t v[64][16]; int n; uint8_t reg[64]; } w = { .n = 0 };
    int32_t node = -1; const ins *I = 0; uint64_t lr = 0;
    for (;;) {
        int got = fread(&r, sizeof r, 1, f) == 1;
        if (got && r.tag == ENTRY) { memcpy(rv[r.reg], r.v, 16); continue; }
        if (got && (r.tag == READ || r.tag == WRITE)) { if (nm < 512) m[nm++] = r; continue; }
        if (got && r.tag == REG) { if (w.n < 64) { w.reg[w.n] = r.reg; memcpy(w.v[w.n++], r.v, 16); } continue; }
        if (got && r.tag == SEEN) { int32_t d = def(r.a); if (d >= 0) addi(&aft, d); continue; }
        if (node >= 0 && I) {                                                    /* finish(): the instruction that has just run */
            int32_t s[64]; int ns = 0;
#define SRC(x) do { int32_t y = (x); int k = 0; while (k < ns && s[k] != y) k++; if (k == ns && y >= 0 && ns < 64) s[ns++] = y; } while (0)
            if (I->elem) nm = cut(m, nm, I->elem);
            int loads = 0, stores = 0;
            for (int i = 0; i < I->nr; i++) SRC(rd[I->r[i]]);
            for (int i = 0; i < nm; i++) {
                acc a = { m[i].a, node, m[i].size };
                if (m[i].tag == READ) { loads++; add(&ld, &a); } else { stores++; add(&st, &a); }
            }
            for (int i = 0; i < nm; i++) if (m[i].tag == READ) for (int k = 0; k < m[i].size; k++) SRC(def(m[i].a + (unsigned)k));
            for (int i = 0; i < ns; i++) addi(&dep, s[i]);
            if (values) {
                for (int i = 0; i < I->nr; i++) if (I->r[i] < 64 && rd[I->r[i]] >= 0) { viarec x = { .reg = I->r[i], .node = rd[I->r[i]] }; memcpy(x.v, rv[I->r[i]], 16); add(&via, &x); }
                for (int i = 0; i < I->nr; i++) if (I->r[i] == FLAGS && rd[FLAGS] >= 0) { viarec x = { .reg = FLAGS, .node = rd[FLAGS] }; add(&via, &x); }
                int32_t seen[64]; int nn = 0;
                for (int i = 0; i < nm; i++) if (m[i].tag == READ) for (int k = 0; k < m[i].size; k++) { int32_t d = def(m[i].a + (unsigned)k); int j = 0; while (j < nn && seen[j] != d) j++; if (d >= 0 && j == nn && nn < 64) { seen[nn++] = d; viarec x = { .reg = MEM, .node = d }; add(&via, &x); } }
            }
            int keep = stores > 0;
            for (int i = 0; i < nm; i++) if (m[i].tag == WRITE && (m[i].pad || memcmp(m[i].v, m[i].old, m[i].size))) keep = 0;
            if (keep) addi(&same, node);
            if (stores && (values || !keep)) for (int i = 0; i < nm; i++) if (m[i].tag == WRITE) for (int k = 0; k < m[i].size; k++) { page *p = find(m[i].a + (unsigned)k, 1); p->def[(m[i].a + (unsigned)k) & 4095] = node; }
            struct { int n; uint8_t v[16]; int32_t src; } mv[64]; int nmv = 0;
            if (values == 1) {
                for (int i = 0; i < nm; i++) if (m[i].tag == WRITE) {
                    int from = -1;
                    if (I->flags & STORE) for (int k = 0; k < I->nr; k++) if (I->r[k] < 64 && !memcmp(rv[I->r[k]], m[i].v, m[i].size)) { from = I->r[k]; break; }
                    for (int k = 0; k < m[i].size; k++) { page *p = find(m[i].a + (unsigned)k, 1); p->len[(m[i].a + (unsigned)k) & 4095] = 0; }
                    if (from >= 0) { page *p = find(m[i].a, 1); unsigned o = m[i].a & 4095; p->len[o] = m[i].size; p->src[o] = rd[from]; p->by[o] = node; }
                }
                if (I->flags & LOAD) for (int i = 0; i < nm; i++) if (m[i].tag == READ) {
                    page *p = find(m[i].a, 0); unsigned o = m[i].a & 4095;
                    if (!p || p->len[o] != m[i].size) continue;
                    int32_t src = p->src[o], by = p->by[o]; int ok = 1;
                    for (int k = 0; k < m[i].size; k++) ok &= def(m[i].a + (unsigned)k) == by;
                    if (!ok) continue;
                    int j = 0; while (j < nmv && (mv[j].n != m[i].size || memcmp(mv[j].v, m[i].v, 16))) j++;
                    if (j == nmv && nmv < 64) nmv++;
                    if (j < 64) { mv[j].n = m[i].size; memcpy(mv[j].v, m[i].v, 16); mv[j].src = src; }
                }
            }
            uint8_t before[64][16]; memcpy(before, rv, sizeof rv);
            for (int i = 0; i < w.n; i++) memcpy(rv[w.reg[i]], w.v[i], 16);
            for (int i = 0; i < I->nw; i++) {
                int g = I->w[i];
                if (g >= 64) { rd[g] = node; continue; }
                if (values) { viarec x = { .reg = (uint8_t)g, .node = node }; memcpy(x.v, rv[g], 16); add(&val, &x); }
                int twin = -1, j = 0;
                if (!loads && values != 2) for (int k = 0; k < I->nr; k++) if (I->r[k] < 64 && kind(I->r[k]) == kind(g) && !memcmp(before[I->r[k]], rv[g], 16)) { twin = I->r[k]; break; }
                while (j < nmv && memcmp(mv[j].v, rv[g], 16)) j++;
                if (j < nmv) rd[g] = mv[j].src;
                else if (twin >= 0) { addi(&copy, node); rd[g] = rd[twin]; }
                else rd[g] = node;
            }
        }
        nm = 0; w.n = 0;
        if (!got) break;
        if (r.tag == DONE) {
            static const int R[] = { 0, 1, 32, 33, 34, 35 };
            for (int i = 0; i < 6; i++) addi(&ret, rd[R[i]]);            /* x0 x1 v0 v1 v2 v3; -1: the call did not write it */
            for (int h = 0; h < 1 << 14; h++) for (page *p = pages[h]; p; p = p->next) for (int k = 0; k < 4096; k++) if (p->def[k] >= 0) { acc a = { p->no << 12 | (unsigned)k, p->def[k], 1 }; add(&wrote, &a); }
            done = 1; sp = r.a; I = 0; continue;
        }
        if (node < 0) memcpy(&lr, rv[30], 8);                                    /* where the call returns to */
        node = (int32_t)r.n;
        uint64_t k = (r.a - base) / 4; if (k >= nt) return 4;
        I = &tab[k];
        add(&pc, &r.a); addi(&doff, (int32_t)dep.n); addi(&voff, (int32_t)via.n); addi(&woff, (int32_t)val.n);
    }
    addi(&doff, (int32_t)dep.n); addi(&voff, (int32_t)via.n); addi(&woff, (int32_t)val.n);
    uint64_t d = (uint64_t)done; add(&end, &d); add(&end, &sp); add(&end, &lr);
    FILE *o = fopen(v[3], "wb"); if (!o) { perror("flow"); return 1; }
    out(o, "end", &end); out(o, "pc", &pc); out(o, "doff", &doff); out(o, "dep", &dep); out(o, "voff", &voff); out(o, "via", &via); out(o, "woff", &woff); out(o, "val", &val);
    out(o, "copy", &copy); out(o, "same", &same); out(o, "loads", &ld); out(o, "stores", &st); out(o, "ret", &ret); out(o, "after", &aft); out(o, "wrote", &wrote);
    return fclose(o) != 0;
}
