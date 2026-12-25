"""The trace behind santa waste, indep and same, recorded by QEMU instead of unicorn: many times faster, and with the newer instructions
(I8MM, BF16 and whatever the installed QEMU knows). Linux only: QEMU's user mode runs a Linux program on Linux.
AI-assisted (Claude), human review required. Experimental.

    python3 -m santa qtrace                 is there a QEMU that can do it, and which one is used
    python3 -m santa qtrace --build DIR     fetch and build one (git, a C compiler, meson, ninja, glib; about four minutes)

The commands choose by themselves; --engine unicorn or --engine qemu decides. SANTA_QEMU names the qemu-aarch64 to use.

Three steps. santa/qemu_rec.c, a plugin, writes down one call: instructions, memory, and what each instruction wrote. santa/flow.c works out downstream who
needs whom, by the rules of santa/waste.py. This file starts both and hands over the same Trace. Unicorn stays the reference, and what runs on a Mac.
"""
import array
import bisect
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NEED = (9, 2)
CPU = ['-cpu', os.environ.get('SANTA_QEMU_CPU', 'neoverse-n2,sve=off')]    # clears memory 64 bytes at a time, as Apple's cores do; with SVE on, a v register is given as its z register
BUILD = os.path.join(os.path.expanduser('~'), '.cache', 'santa', 'qemu', 'bin', 'qemu-aarch64')


def built(name, args, tmp=None):
    """a program or library built from santa's own C, kept until its source changes"""
    d = os.path.join(tmp or tempfile.gettempdir(), f'santa_hot_{os.getuid()}')
    os.makedirs(d, mode=0o700, exist_ok=True)
    if os.stat(d).st_uid != os.getuid():
        raise SystemExit(f'santa: {d} belongs to somebody else')
    src = os.path.join(HERE, name)
    out = os.path.join(d, os.path.splitext(name)[0] + ''.join(a for a in args if a.startswith('-DAPI')).replace('=', ''))
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
        cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
        if not cc:
            raise SystemExit('santa: the QEMU tracer needs a C compiler')
        t = f'{out}.{os.getpid()}'
        r = subprocess.run([cc, '-O2', *args, '-o', t, src], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'santa: {name} does not build:\n{r.stderr}')
        os.replace(t, out)
    return out


def tiny():
    """a static AArch64 program that only exits: enough to see whether a plugin loads"""
    code = struct.pack('<3I', 0xD2800000, 0xD2800BA8, 0xD4000001)                 # mov x0, #0; mov x8, #93; svc #0
    a = 0x400000
    h = b'\x7fELF\x02\x01\x01' + bytes(9) + struct.pack('<HHIQQQIHHHHHH', 2, 183, 1, a + 120, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    return h + struct.pack('<IIQQQQQQ', 1, 5, 0, a, a, 132, 132, 4096) + code


FOUND = {}


def find():
    """(qemu-aarch64, the plugin that fits it), or (None, why not)"""
    key = os.environ.get('SANTA_QEMU', '')
    if key not in FOUND:
        FOUND[key] = look(key)
    return FOUND[key]


def look(key):
    if platform.system() != 'Linux':
        return None, 'QEMU runs Linux programs on Linux only'
    q = key or (BUILD if os.path.exists(BUILD) else shutil.which('qemu-aarch64') or shutil.which('qemu-aarch64-static'))
    if not q or not shutil.which(q):
        return None, f'no {key or "qemu-aarch64"} here'
    v = subprocess.run([q, '--version'], capture_output=True, text=True).stdout.split('version ')[-1].split()
    try:
        ver = tuple(int(x) for x in v[0].split('.')[:2])
    except (IndexError, ValueError):
        return None, f'{q} does not say its version'
    if ver < NEED:
        return None, f'{q} is version {v[0]}; its plugins cannot read registers and memory before {NEED[0]}.{NEED[1]}'
    with tempfile.TemporaryDirectory(prefix='santa_q.') as d:
        exe = os.path.join(d, 'tiny')
        with open(exe, 'wb') as f:
            f.write(tiny())
        os.chmod(exe, 0o755)
        why = ''
        for api in (7, 6, 5, 4):
            so = built('qemu_rec.c', ['-shared', '-fPIC', f'-DAPI={api}'])
            r = subprocess.run([q, *CPU, '-plugin', f'{so},entry=400078,base=400000,count=64,out={d}/o,cover=1', exe], capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(f'{d}/o'):
                return q, so
            if 'requires API' not in r.stderr:
                why = (r.stderr or r.stdout).strip().split('\n')[-1] or f'exit status {r.returncode}'
        return None, f'{q} does not take plugins: {why[:200]}'


class Arrays:
    """the sections flow wrote"""
    KIND = {'end': 'Q', 'pc': 'Q', 'doff': 'i', 'dep': 'i', 'voff': 'i', 'woff': 'i', 'copy': 'i', 'same': 'i', 'ret': 'i', 'after': 'i'}
    SIZE = {'via': 24, 'val': 24, 'loads': 16, 'stores': 16, 'wrote': 16}

    def __init__(self, path):
        with open(path, 'rb') as f:
            while True:
                h = f.read(16)
                if len(h) < 16:
                    break
                name, n = h[:8].rstrip(b'\0').decode(), struct.unpack('<Q', h[8:])[0]
                if name in self.KIND:
                    a = array.array(self.KIND[name])
                    a.frombytes(f.read(n * a.itemsize))
                else:
                    a = f.read(n * self.SIZE[name])
                setattr(self, name, a)


def regname(k):
    return f'x{k}' if k < 31 else 'sp' if k == 31 else f'v{k - 32}' if k < 64 else 'nzcv' if k == 64 else 'mem' if k == 255 else f'r{k}'


def trace(program, data, elf, entry, args, call, limit, stdin, files, values, after, Trace, Code, FLAGS):
    """(Trace, Code) of the call, or None if this QEMU cannot; the same fields as santa/waste.py fills"""
    from .waste import elem
    q, so = find()
    if not q:
        raise SystemExit(f'santa: --engine qemu: {so}. See santa qtrace')
    segs = [(a, d) for a, size, d, prot in elf.loads() if prot & 4 or prot & 1 and not prot & 2]
    lo, hi = min(a for a, d in segs) & ~3, max(a + len(d) for a, d in segs)

    def word(pc, n):
        for a, d in segs:
            if a <= pc < a + len(d):
                return bytes(d[pc - a:pc - a + n])
        raise SystemExit(f'santa: no code at {pc:#x}')
    code, count = Code(word), (hi - lo) // 4 + 1
    ids = {**{f'x{i}': i for i in range(31)}, 'sp': 31, **{f'v{i}': 32 + i for i in range(32)}, FLAGS: 64}
    with tempfile.TemporaryDirectory(prefix='santa_q.', dir=os.environ.get('SANTA_TMP')) as d:
        work = os.path.join(d, 'cwd')
        os.mkdir(work)
        for n, b in (files or {}).items():
            p = os.path.normpath(os.path.join(work, n.lstrip('/')))
            if not p.startswith(work + os.sep) or n.startswith('/'):
                raise SystemExit(f'santa: --engine qemu takes --file names inside the working directory, not {n}')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f:
                f.write(b)
        with open(f'{d}/in', 'wb') as f:
            f.write(stdin)

        zva = 512 if CPU[1].startswith('max') else 64

        def go(extra, out):
            opt = f'{so},entry={entry:x},base={lo:x},count={count},call={call},limit={limit},zva={zva},out={out}{extra}'
            with open(f'{d}/in', 'rb') as i:
                r = subprocess.run([q, *CPU, '-seed', '1', '-0', program, '-plugin', opt, os.path.abspath(program), *args], stdin=i, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, cwd=work, env={'PATH': '/bin', 'HOME': '/', 'LANG': 'C'})
            return r
        free = shutil.disk_usage(d).free
        r = go(',cover=1', f'{d}/cover')
        seen = open(f'{d}/cover', 'rb').read() if os.path.exists(f'{d}/cover') else b''
        if not any(seen):
            raise SystemExit(f'santa: call {call} did not run under QEMU (exit status {r.returncode}){": " + r.stderr.decode(errors="replace").strip()[-300:] if r.stderr else ""}')
        for _ in range(4):
            rec, tab, more = bytearray(8 * count), bytearray(32 * count), {}
            for k in (k for k, b in enumerate(seen) if b):
                rs, ws, br, text, mn = code.get(lo + 4 * k)
                if len(rs) > 14 or len(ws) > 14:
                    raise SystemExit(f'santa: too many registers in {text}')
                num = [ids[x] if x in ids else more.setdefault(x, 65 + len(more)) for x in (*rs, *ws)]
                r8, w8 = num[:len(rs)], num[len(rs):]
                keep = [x for x in w8 if x < 64] + ([0] if mn == 'svc' else [])      # a system call answers in x0
                rec[8 * k:8 * k + 1 + len(keep)] = bytes([len(keep), *keep])
                if mn == 'dc' and 'zva' in text:
                    rec[8 * k:8 * k + 2] = bytes([128, ids[Code.reg(text.split(',')[1].strip())]])
                tab[32 * k:32 * k + 4] = bytes([(mn[:2] == 'st') | (mn in ('ldr', 'ldp', 'ldur')) << 1, len(rs), len(ws), elem(text)])
                tab[32 * k + 4:32 * k + 4 + len(r8)] = bytes(r8)
                tab[32 * k + 18:32 * k + 18 + len(w8)] = bytes(w8)
            with open(f'{d}/rec', 'wb') as f:
                f.write(rec)
            with open(f'{d}/tab', 'wb') as f:
                f.write(tab)
            if free < 200 * min(limit, 3_000_000):
                raise SystemExit(f'santa: too little room in {d} for the recording: set SANTA_TMP')
            go(f',table={d}/rec' + (',after=1' if after else ''), f'{d}/raw')
            r = subprocess.run([built('flow.c', []), f'{d}/raw', f'{d}/tab', f'{d}/out', f'{lo:x}', str(2 if values == 'raw' else int(bool(values)))], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f'santa: the analysis of the recording failed ({r.returncode}): {r.stderr.strip()}')
            A = Arrays(f'{d}/out')
            new = {(pc - lo) // 4 for pc in set(A.pc)} - {k for k, b in enumerate(seen) if b}
            if not new:
                break
            seen = bytearray(seen)                               # the second run took another path: learn it and record again
            for k in new:
                seen[k] = 1
        else:
            raise SystemExit('santa: the program takes another path in every run')
    return hand_over(A, Trace, code, values, limit), code


class ByNode:
    """{step: [(address, size)]} read from the recorder's array, which is in the order of the steps"""

    def __init__(self, raw):
        self.raw = raw
        a = array.array('i')
        a.frombytes(raw)
        self.node = a[2::4]                                       # each record: address (8 bytes), step (4), size (4)

    def _at(self, i):
        k = bisect.bisect_left(self.node, i)
        while k < len(self.node) and self.node[k] == i:
            yield struct.unpack_from('<QiI', self.raw, 16 * k)[::2]
            k += 1

    def get(self, i, other=None):
        return list(self._at(i)) or other

    def __getitem__(self, i):
        x = self.get(i)
        if x is None:
            raise KeyError(i)
        return x

    def __contains__(self, i):
        k = bisect.bisect_left(self.node, i)
        return k < len(self.node) and self.node[k] == i

    def items(self):
        last, x = None, []
        for a, node, n in struct.iter_unpack('<QiI', self.raw):
            if node != last:
                if x:
                    yield last, x
                last, x = node, []
            x.append((a, n))
        if x:
            yield last, x


NAMES = [regname(k) for k in range(256)]


class Via:
    """{step: [(register or 'mem', the step it comes from, its value)]}, decoded when asked for"""

    def __init__(self, off, raw):
        self.off, self.raw = off, raw

    def _row(self, i):
        return [(NAMES[r], j, None if r >= 64 else lo | hi << 64) for r, j, lo, hi in struct.iter_unpack('<B3xiQQ', self.raw[24 * self.off[i]:24 * self.off[i + 1]])]

    def get(self, i, other=None):
        return self._row(i) if 0 <= i < len(self.off) - 1 else other

    __getitem__ = _row

    def items(self):
        return ((i, self._row(i)) for i in range(len(self.off) - 1))


class Val(Via):
    """{step: {register: what it wrote}}"""

    def _row(self, i):
        return {NAMES[r]: lo | hi << 64 for r, _, lo, hi in struct.iter_unpack('<B3xiQQ', self.raw[24 * self.off[i]:24 * self.off[i + 1]])}

    __getitem__ = _row

    def __contains__(self, i):
        return 0 <= i < len(self.off) - 1 and self.off[i + 1] > self.off[i]


def hand_over(A, Trace, code, values, limit):
    from .waste import RESULTS, Lists
    T = Trace()
    T.done, T.sp = bool(A.end[0]), A.end[1]
    T.pc, T.deps = A.pc, Lists(A.doff, A.dep)
    br = {pc: code.get(pc)[2] in ('cond', 'ind') for pc in set(T.pc)}
    T.control = [i for i, pc in enumerate(T.pc) if br[pc]]
    T.copy, T.same_store, T.after = A.copy.tolist(), set(A.same), set(A.after)
    T.results, T.back = {r: n for r, n in zip(RESULTS, A.ret) if n >= 0}, A.end[2]
    T.loads, T.stores = ByNode(A.loads), ByNode(A.stores)
    T.wrote = {a: node for a, node, _ in struct.iter_unpack('<QiI', A.wrote)}
    if values:
        T.via, T.val = Via(A.voff, A.via), Val(A.woff, A.val)
    return T


def build(where):
    """QEMU's user mode for AArch64 programs, from its own source"""
    for t in ('git', 'ninja', 'meson', 'pkg-config'):
        if not shutil.which(t):
            raise SystemExit(f'santa qtrace --build needs {t}')
    src = os.path.join(where, 'qemu')
    if not os.path.exists(src):
        subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'v11.2.0', 'https://github.com/qemu/qemu', src], check=True)
    fp, tm = os.path.join(src, 'tests/fp/meson.build'), os.path.join(src, 'tests/meson.build')
    s = open(tm).read()
    if "\n  subdir('fp')" in s:                                    # its floating-point tests fetch more repositories, and are not needed
        open(tm, 'w').write(s.replace("\n  subdir('fp')", "\n  # subdir('fp')"))
        open(fp, 'w').close()
    b = os.path.join(src, 'build-santa')
    os.makedirs(b, exist_ok=True)
    subprocess.run(['../configure', '--target-list=aarch64-linux-user', '--enable-plugins', '--disable-docs', '--disable-tools', '--disable-system'], cwd=b, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['ninja', 'qemu-aarch64'], cwd=b, check=True)
    os.makedirs(os.path.dirname(BUILD), exist_ok=True)
    shutil.copy2(os.path.join(b, 'qemu-aarch64'), BUILD)
    print(f'Built {BUILD}')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['--build'] and len(argv) == 2:
        return build(os.path.abspath(argv[1]))
    if argv:
        print(__doc__.strip())
        return 0 if argv[0] in ('-h', '--help') else 2
    q, so = find()
    print(f'QEMU: {q}, with santa\'s recorder. santa waste, indep and same use it.' if q else f'No QEMU for tracing: {so}. The commands use unicorn.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
