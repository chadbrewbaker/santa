"""santa tables: check an assembly file's lookup tables against their specs, for every index.

Hand-written assembly carries tables (tbl patterns that pack bytes, newline positions, counts, addv weights)
that stand in for an instruction another ISA has: NEON's `tbl` with a 256-row pattern table plays AVX-512's
`vpcompressb`/`vpcompressw`. This tool reads the tables out of the .S file and checks every row against a
spec written from the instruction it replaces, then checks the whole idiom (weights -> addv -> row -> tbl ->
store, advance by the count) against the compress semantics for every mask. That is avenue N17 (porting with
an equivalence proof) for the data-dependent shuffles the fixed-shuffle model of `santa shuffle` cannot hold.
"""
import argparse
import itertools
import re
import sys

SIZES = {'.byte': 1, '.short': 2, '.hword': 2, '.2byte': 2, '.long': 4, '.word': 4, '.4byte': 4, '.quad': 8,
         '.8byte': 8}


def read_tables(path):
    """{label: (element size, [values])} for every label followed by data directives."""
    out, cur = {}, None
    for line in open(path):
        line = re.sub(r'/\*.*?\*/|//.*', '', line).strip()
        m = re.match(r'^([A-Za-z_.$][\w.$]*):\s*(.*)$', line)
        if m:
            cur = m.group(1)
            line = m.group(2).strip()
            if not line:
                continue
        if cur is None or not line:
            continue
        d = line.split(None, 1)
        if d[0] in SIZES and len(d) == 2:
            try:
                vals = [int(x.strip(), 0) for x in d[1].split(',') if x.strip()]
            except ValueError:          # symbolic entries (jump tables): not a data table
                cur = None
                continue
            size, old = out.get(cur, (SIZES[d[0]], []))
            out[cur] = (size, old + vals)
        elif d[0].startswith('.') or d[0].isupper() or d[0].startswith('OBJ'):
            continue        # alignment, sections, macros: the table may continue
        else:
            cur = None      # an instruction: the data ended
    return out


def bits(m, n=8):
    return [i for i in range(n) if m >> i & 1]


def fields16(q):
    return [q >> (16 * k) & 0xFFFF for k in range(4)]


# ---------------------------------------------------------------- specs, from the instruction each table replaces

def spec_pack_clear(m, base):
    """tbl indices of the bytes whose mask bit is clear, packed, then 0xff (vpcompressb of the complement)."""
    idx = [base + i for i in range(8) if not m >> i & 1]
    return idx + [0xFF] * (8 - len(idx))


def spec_positions(m, base):
    """4 x 16-bit positions of the set bits (the first four); with more than four, the 4th repeats the 3rd
    (day04_fast.c init_v2: 'a line of length -1'); unused fields 0."""
    p = bits(m)
    c = len(p)
    f = [base + x for x in p[:4]] + [0] * (4 - min(c, 4))
    if c > 4:
        f[3] = f[2]
    return f


def spec_pack_halves(m):
    """16 tbl indices: the byte pairs of the 16-bit lanes whose mask bit is set, packed, then 255
    (vpcompressw)."""
    idx = [b for i in bits(m) for b in (2 * i, 2 * i + 1)]
    return idx + [255] * (16 - len(idx))


def check_day4(path):
    t = read_tables(path)
    rep = []
    shl, shh = t['d4a_shl'][1], t['d4a_shh'][1]
    pt, pth, ct, nn = t['d4a_pt'][1], t['d4a_pth'][1], t['d4a_ct'][1], t['d4a_nn'][1]
    for name, vals, n in (('d4a_shl', shl, 2048), ('d4a_shh', shh, 2048), ('d4a_pt', pt, 256), ('d4a_pth', pth, 256),
                          ('d4a_ct', ct, 256), ('d4a_nn', nn, 256)):
        if len(vals) != n:
            rep.append(f'{name}: {len(vals)} entries, expected {n}')
    bad = []
    for m in range(256):
        if shl[8 * m:8 * m + 8] != spec_pack_clear(m, 0):
            bad.append(f'd4a_shl[{m}]')
        if shh[8 * m:8 * m + 8] != spec_pack_clear(m, 8):
            bad.append(f'd4a_shh[{m}]')
        if fields16(pt[m]) != spec_positions(m, 0):
            bad.append(f'd4a_pt[{m}] = {fields16(pt[m])}, spec {spec_positions(m, 0)}')
        if fields16(pth[m]) != [x + 8 if k < min(len(bits(m)), 4) else 0 for k, x in enumerate(spec_positions(m, 0))]:
            bad.append(f'd4a_pth[{m}] = {fields16(pth[m])}')
        if ct[m] != 2 * min(len(bits(m)), 4):
            bad.append(f'd4a_ct[{m}]')
        if nn[m] != 8 - len(bits(m)):
            bad.append(f'd4a_nn[{m}]')
        # the idiom: tbl with the row packs exactly the non-newline cells, in order (vpcompressb)
        cells = [('c', i) for i in range(16)]
        packed = [cells[j] if j < 16 else None for j in shl[8 * m:8 * m + 8]]
        if packed[:nn[m]] != [cells[i] for i in range(8) if not m >> i & 1]:
            bad.append(f'idiom at mask {m}')
    w = t.get('d4a_w', (1, []))[1]
    if w != [1 << (i % 8) for i in range(16)]:
        bad.append('d4a_w is not 2^i per byte')
    return rep + bad, 'Day 4: 6 tables x 256 masks, and the tbl pack against vpcompressb, all checked'


def check_day5(path):
    t = read_tables(path)
    ct, cw = t['d5a_ct'][1], t['d5a_cw'][1]
    bad = []
    if len(ct) != 4096:
        bad.append(f'd5a_ct: {len(ct)} bytes, expected 256 x 16')
    if cw != [256 + (1 << i) for i in range(8)]:
        bad.append(f'd5a_cw = {cw}')
    for m in range(256):
        row = ct[16 * m:16 * m + 16]
        if row != spec_pack_halves(m):
            bad.append(f'd5a_ct[{m}]')
            continue
        # the idiom (EMIT): weights of the changed lanes, addv, count = sum >> 8, bits = sum & 0xff,
        # tbl {v18} with row[bits], store 16 bytes, advance by 2 count bytes
        s = sum(cw[i] for i in bits(m))
        if s >= 1 << 16:
            bad.append(f'addv overflows at {m}')
        count, b = s >> 8, s & 0xFF
        lanes = [('v', i) for i in range(8)]
        vbytes = [(l, h) for l in lanes for h in (0, 1)]
        out = [vbytes[j] if j < 16 else 0 for j in ct[16 * b:16 * b + 16]]
        want = [(l, h) for l in (lanes[i] for i in bits(m)) for h in (0, 1)]
        if out[:2 * count] != want or count != len(bits(m)):
            bad.append(f'idiom at mask {m}')
    return bad, 'Day 5: d5a_ct (256 x 16) and d5a_cw, and the whole EMIT idiom against vpcompressw, all 256 masks'


CHECKS = {'day4': check_day4, 'day5': check_day5}


def main(argv=None):
    p = argparse.ArgumentParser(prog='santa tables', description=__doc__.split('\n\n')[0])
    p.add_argument('which', choices=sorted(CHECKS))
    p.add_argument('file', help='the .S file holding the tables')
    a = p.parse_args(argv)
    try:
        bad, what = CHECKS[a.which](a.file)
    except KeyError as e:
        raise SystemExit(f'santa tables {a.which}: {a.file} has no table called {e.args[0]}')
    if bad:
        print(f'{len(bad)} problems: ' + '; '.join(bad[:12]))
        return 1
    print('proved: ' + what)
    return 0


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------- N34: infer what a table stands in for

def _library():
    pop = lambda m: bin(m).count('1')
    lib = []
    for base in (0, 8, 16):
        lib.append((f'tbl pattern: pack the clear-bit bytes (+{base}), then 0xff  ~ vpcompressb of ~mask', 8,
                    lambda m, base=base: spec_pack_clear(m, base)))
        lib.append((f'tbl pattern: pack the set-bit bytes (+{base}), then 0xff  ~ vpcompressb', 8,
                    lambda m, base=base: [base + i for i in bits(m)] + [0xFF] * (8 - pop(m))))
    lib.append(('tbl pattern: pack the set 16-bit lanes, then 255  ~ vpcompressw', 16, spec_pack_halves))
    lib.append(('positions of the set bits, 4 x 16 bits, 4th = 3rd past four', 1, lambda m: [sum(x << (16 * k) for k, x in enumerate(spec_positions(m, 0)))]))
    lib.append(('positions + 8 in the used fields', 1, lambda m: [sum((x + 8 if k < min(pop(m), 4) else 0) << (16 * k) for k, x in enumerate(spec_positions(m, 0)))]))
    lib.append(('positions of the set bits, 8 x 16 bits, then 0', 8, lambda m: bits(m) + [0] * (8 - pop(m))))
    lib.append(('popcount', 1, lambda m: [pop(m)]))
    lib.append(('8 - popcount', 1, lambda m: [8 - pop(m)]))
    lib.append(('2 x min(popcount, 4)', 1, lambda m: [2 * min(pop(m), 4)]))
    return lib


def infer(path):
    """For every table of 256 rows (or a whole-row constant), name the spec from the library it matches."""
    out = []
    consts = {'powers of two per byte, x2': [1 << (i % 8) for i in range(16)],
              'powers of two per byte': [1 << i for i in range(8)],
              '256 + 2^i per 16-bit lane (count and mask in one addv)': [256 + (1 << i) for i in range(8)],
              'iota': list(range(8)), 'iota 16': list(range(16))}
    for name, (size, vals) in read_tables(path).items():
        hit = None
        for cname, cv in consts.items():
            if vals == cv:
                hit = cname
        if hit is None and len(vals) % 256 == 0:
            per = len(vals) // 256
            for label, width, f in _library():
                if width == per and all(vals[per * m:per * m + per] == f(m) for m in range(256)):
                    hit = label
                    break
        out.append((name, size, len(vals), hit))
    return out


def main_derive(argv):
    found = derive(argv[0])
    for y, how, nbytes in found:
        print(f'  {y} ({nbytes} bytes) = {how}')
    if not found:
        print('  no table is a cheap transform of another')
    return 0


def main_infer(argv):
    if len(argv) != 1 or argv[0].startswith('-'):
        print('usage: santa tables infer FILE.s     name the instruction each lookup table stands in for')
        return 0 if argv[:1] in (['-h'], ['--help']) else 2
    for name, size, n, hit in infer(argv[0]):
        print(f'  {name:12s} {n:5d} x {size} bytes: {hit or "not recognized"}')
    return 0


# ---------------------------------------------------------------- N33: one table derived from another

def derive(path, rows=256):
    """Pairs of tables (same row count) where one is the other with a cheap per-row transform:
    OR with a constant byte, ADD a constant, or byte pairs (b, b | 1) interleaved (a zip). Each found transform
    holds on every row; it trades the bytes of a table for one or two instructions per use."""
    t = read_tables(path)
    names = [n for n, (sz, v) in t.items() if len(v) % rows == 0 and len(v) >= rows]
    out = []
    for x, y in itertools.permutations(names, 2):
        sx, vx = t[x]
        sy, vy = t[y]
        if sx == sy and len(vx) == len(vy):
            for c in (1, 2, 4, 8, 16, 32, 64, 128):
                if all((a | c) == b for a, b in zip(vx, vy)) and vx != vy:
                    out.append((y, f'{x} | {c} (one orr per use)', len(vy) * sy))
            d = {(b - a) % 256 for a, b in zip(vx, vy)}
            if len(d) == 1 and 0 not in d and sx == 1:
                out.append((y, f'{x} + {d.pop()} (one add per use)', len(vy)))
        if sx == 1 and sy == 1 and len(vy) == 2 * len(vx):
            # y row of 2r bytes == interleave(x row, x row | 1), with x holding 2 * lane index (255 kept)
            r = len(vx) // rows
            ok = all(vy[2 * r * m:2 * r * m + 2 * r] == [z for b in vx[r * m:r * m + r] for z in (b, b | 1)]
                     for m in range(rows))
            if ok:
                out.append((y, f'zip({x}, {x} | 1) (orr + zip1 per use)', len(vy)))
    return out


def byte_table_for_halves(rows=256):
    """The 2 KB table whose zip with itself | 1 gives the vpcompressw patterns: 2 x lane index, then 255."""
    return [b for m in range(rows) for b in [2 * i for i in bits(m)] + [255] * (8 - len(bits(m)))]


# ---------------------------------------------------------------- N50: keep the table, or compute?

def table_or_compute(table_bytes, working_set_bytes, extra_ops_per_use, l1_bytes=128 * 1024):
    """A first-order rule, checked against N33 (Day 4: deriving a 2 KB table with one `orr` per use was 1.8%
    slower): a table that fits in L1 together with the kernel's working set costs one load per use and no
    misses after the first touch (compulsory transfers only, Memory.lean), so replacing it by computation
    can only add `extra_ops_per_use`. Compute instead only when the table would push the working set out of
    L1. Returns 'table' or 'compute', with the reason."""
    if table_bytes + working_set_bytes <= l1_bytes:
        return 'table', (f'{table_bytes} + {working_set_bytes} bytes fit in L1 ({l1_bytes}): misses are '
                         f'compulsory only, and computing adds {extra_ops_per_use} op(s) per use')
    return 'compute', f'{table_bytes + working_set_bytes} bytes exceed L1 ({l1_bytes}): the table costs capacity misses'


# ---------------------------------------------------------------- tables built at run time, against a spec

RUNTIME_SPECS = {}


def runtime_spec(name, doc):
    def reg(f):
        RUNTIME_SPECS[name] = (f, doc)
        return f
    return reg


@runtime_spec('copy-origin', 'string grown by reversed self-copies (step n appends, reversed, the n letters from the '
                             'nth): row L0 = seed length, column p = the seed position letter p comes from')
def _copy_origin(L0, p, _cache={}):
    # built literally, letter by letter, independent of any closed form: each letter is its seed position
    s = _cache.setdefault(L0, list(range(L0)))
    n = len(s) and (_cache.get(('step', L0), 1))
    while len(s) <= p:
        s.extend(reversed(s[n - 1:2 * n - 1]))
        n += 1
    _cache[('step', L0)] = n
    return s[p]


@runtime_spec('tri-step', 'column q -> the smallest n with n(n + 1)/2 > q (one row)')
def _tri_step(_row, q):
    n = 1
    while n * (n + 1) // 2 <= q:
        n += 1
    return n


DRIVER = r'''
#include <stdio.h>
#include <stdint.h>
%(include)s
int main(void)
{
    %(init)s;
    const unsigned char *p = (const unsigned char *)&(%(table)s);
    fwrite(p, 1, %(nbytes)d, stdout);
    return 0;
}
'''


def runtime(src, init, table, spec, rows, cols, elem=1, row0=0, col0=0, cc=None, cflags=()):
    """Build src with a small driver that calls init() and writes the table's bytes; compare element
    [r][c] (r = row0.., c = col0..) with spec(r, c). Returns ([problems], checked count)."""
    import os, shutil, subprocess, tempfile
    cc = cc or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    f = RUNTIME_SPECS[spec][0]
    nbytes = rows * cols * elem
    with tempfile.TemporaryDirectory() as d:
        drv, exe = os.path.join(d, 'drv.c'), os.path.join(d, 'drv')
        open(drv, 'w').write(DRIVER % {'include': f'#include "{os.path.abspath(src)}"', 'init': init or '(void)0',
                                       'table': table, 'nbytes': nbytes})
        b = subprocess.run([cc, '-O1', '-w', *cflags, '-o', exe, drv, '-lm'], capture_output=True, text=True)
        if b.returncode:
            raise RuntimeError(b.stderr[-2000:])
        raw = subprocess.run([exe], capture_output=True, check=True).stdout
    if len(raw) != nbytes:
        return [f'read {len(raw)} bytes, wanted {nbytes}'], 0
    bad = []
    for r in range(rows):
        for c in range(cols):
            k = (r * cols + c) * elem
            v = int.from_bytes(raw[k:k + elem], 'little')
            w = f(row0 + r, col0 + c)
            if v != w:
                bad.append(f'[{row0 + r}][{col0 + c}] = {v}, spec {w}')
    return bad, rows * cols


def main_runtime(argv):
    p = argparse.ArgumentParser(prog='santa tables runtime',
                                description='check a table a C program builds at run time against a spec, every entry')
    p.add_argument('src', help='the C file (compiled with the driver; define away its main with --cflag)')
    p.add_argument('--table', required=True, help='a C expression for the table\'s first element to check, e.g. ORIG[2]')
    p.add_argument('--init', default='', help='a C statement that builds it, e.g. d8_init()')
    p.add_argument('--spec', required=True, choices=sorted(RUNTIME_SPECS))
    p.add_argument('--rows', type=int, default=1)
    p.add_argument('--cols', type=int, required=True)
    p.add_argument('--elem', type=int, default=1, help='bytes per element (little-endian)')
    p.add_argument('--row0', type=int, default=0, help='the spec\'s row number of the first row')
    p.add_argument('--cflag', action='append', default=[])
    a = p.parse_args(argv)
    bad, n = runtime(a.src, a.init, a.table, a.spec, a.rows, a.cols, a.elem, a.row0, cflags=a.cflag)
    if bad:
        print(f'{len(bad)} of {n} entries wrong: ' + '; '.join(bad[:12]))
        return 1
    print(f'proved: all {n:,} entries of {a.table} match {a.spec} ({RUNTIME_SPECS[a.spec][1]})')
    return 0
