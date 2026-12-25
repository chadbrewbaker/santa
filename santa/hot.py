"""santa hot: where a program spends its time, loop by loop, and the most each loop could still give.
AI-assisted (Claude), human review required.

    python3 -m santa hot [--top N] [--every US] [--json OUT] -- PROGRAM ARGS...
    python3 -m santa hot --read RECORDING PROGRAM       a recording made elsewhere

Runs the program once with a small sampler loaded into it (santa/hot_rec.c, built with cc on first use), so it needs no root, no
perf and no manifest, and works on macOS and Linux, for C, C++ or anything compiled, with threads. Build with -g to see source lines.

For each loop:
    self    share of the samples in the loop's own instructions, loops inside it not counted
    with    share of the samples in the loop, in the loops inside it, and in what it calls (callers need frame pointers: always there
            on macOS; elsewhere build with -fno-omit-frame-pointer)
    limit   how much faster the whole program gets if this loop took no time at all: 1 / (1 - with). No change to the loop beats it.

Loops are read from the machine code: a backward branch and what it jumps over. So a loop the compiler unrolled, or split into a fast
and a slow part, shows as it runs, and code inlined from another function carries that function's name.
What a sample says is where time went, not why: `santa native counters` tells about cache misses and branches, `santa indep` whether
the loop's iterations need each other, `santa same` what it computes again and again.
"""
import argparse
import bisect
import collections
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from .native_prof import ended

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = platform.system() == 'Darwin'


def recorder():
    """path of the built recorder; built again when its source is newer"""
    src = os.path.join(HERE, 'hot_rec.c')
    out = os.path.join(tempfile.gettempdir(), f'santa_hot_{os.getuid()}')
    os.makedirs(out, mode=0o700, exist_ok=True)
    if os.stat(out).st_uid != os.getuid():
        raise SystemExit(f'santa hot: {out} belongs to somebody else')
    lib = os.path.join(out, 'hot_rec.dylib' if MAC else 'hot_rec.so')
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        cc = shutil.which('cc') or shutil.which('clang') or shutil.which('gcc')
        if not cc:
            raise SystemExit('santa hot needs a C compiler for its recorder')
        tmp = f'{lib}.{os.getpid()}'
        flags = ['-dynamiclib'] if MAC else ['-shared', '-fPIC', '-ldl', '-lpthread']
        r = subprocess.run([cc, '-O2', '-o', tmp, src, *flags], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'santa hot: the recorder does not build:\n{r.stderr}')
        os.replace(tmp, lib)
    return lib


def static_elf(path):
    try:
        with open(path, 'rb') as f:
            d = f.read(4096)
    except OSError:
        return False
    if d[:4] != b'\x7fELF' or d[4] != 2:
        return False
    off, n = int.from_bytes(d[32:40], 'little'), int.from_bytes(d[56:58], 'little')
    return all(int.from_bytes(d[off + 56 * k:off + 56 * k + 4], 'little') != 3 for k in range(n))


def alone(cmd, cwd=None, wait=60):
    """does the program end badly without the sampler too? Says whose fault it is"""
    try:
        r = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=wait).returncode
    except subprocess.TimeoutExpired:
        return f'By itself it was still running after {wait} s, so look at the sampler.'
    if r:
        return f'It does the same without the sampler ({ended(r)}): run it by itself first, from this folder; a file it wants may not be here.'
    return 'By itself it ends well, so this is the sampler\'s fault (or its standard input was needed): please report it.'


def record(cmd, every=1000, cwd=None, stdout=None):
    """(recording as text, exit status) of the process of cmd with the most samples"""
    exe = shutil.which(cmd[0]) or cmd[0]
    if static_elf(exe):
        raise SystemExit(f'santa hot: {cmd[0]} is statically linked, so the sampler cannot be loaded into it: link it without -static')
    d = tempfile.mkdtemp(prefix='santa_hot.')
    try:
        env = {**os.environ, 'SANTA_HOT_OUT': os.path.join(d, 'h'), 'SANTA_HOT_US': str(every),
               'DYLD_INSERT_LIBRARIES' if MAC else 'LD_PRELOAD': recorder()}
        try:
            rc = subprocess.run([exe, *cmd[1:]], env=env, cwd=cwd, stdout=stdout).returncode
        except OSError as e:
            raise SystemExit(f'santa hot: {cmd[0]}: {e.strerror}')
        texts = [open(f).read() for f in glob.glob(os.path.join(d, 'h.*'))]
        if not texts:
            if rc:
                raise SystemExit(f'santa hot: {cmd[0]} left no recording ({ended(rc)}). {alone([exe, *cmd[1:]], cwd)}')
            why = 'macOS keeps libraries out of its own programs and out of hardened ones' if MAC else 'it may be a script or set-uid'
            raise SystemExit(f'santa hot: {cmd[0]} left no recording (exit status {rc}): {why}')
        return max(texts, key=lambda t: t.count('\ns ')), rc
    finally:
        shutil.rmtree(d, ignore_errors=True)


class Recording:
    def __init__(self, text):
        self.images, self.stacks, self.wall, self.cpu, self.lost = [], collections.Counter(), 0, 0, 0
        for l in text.split('\n'):
            f = l.split(' ')
            if f[0] == 'image':
                self.images.append((int(f[1], 16), int(f[2], 16), ' '.join(f[3:])))
            elif f[0] == 's':
                self.stacks[tuple(int(x, 16) for x in f[1:])] += 1
            elif f[0] == 'time':
                self.wall, self.cpu = int(f[1]) / 1e9, int(f[2]) / 1e9
            elif f[0] == 'samples':
                self.lost = int(f[2])
        self.main = self.images[0][2] if self.images else ''
        self.images.sort()
        self.lows = [i[0] for i in self.images]
        self.n = sum(self.stacks.values())

    def find(self, pc):
        """(image path, address in the file) of a program counter"""
        k = bisect.bisect_right(self.lows, pc) - 1
        if k < 0:
            return None, pc
        _, slide, path = self.images[k]
        return path, pc - slide


def tool(*names):
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    if MAC:
        for n in names:
            r = subprocess.run(['xcrun', '-f', n], capture_output=True, text=True)
            if not r.returncode:
                return r.stdout.strip()
    return None


BRANCH = re.compile(r'^(b|b\.\w+|bc\.\w+|cbz|cbnz|tbz|tbnz|j\w+)$')
INSN = re.compile(r'^\s*([0-9a-f]+):\s+(.*?)\s*$')


class Image:
    """functions, instructions and loops of one binary, read on demand"""

    def __init__(self, path):
        self.path, self.fns, self.code = path, [], {}
        nm = tool('nm', 'llvm-nm')
        ok = nm and os.path.exists(path)
        r = subprocess.run([nm, '-nC', path], capture_output=True, text=True).stdout if ok else ''
        if ok and not r.strip() and not MAC:
            r = subprocess.run([nm, '-nCD', path], capture_output=True, text=True).stdout
        for l in r.split('\n'):
            m = re.match(r'^([0-9a-f]+) ([tTwWuVi]) (.*)$', l)
            if m and not m.group(3).startswith(('$', 'ltmp', 'GCC_except')):
                a, n = int(m.group(1), 16), m.group(3)
                n = n[1:] if MAC and n.startswith('_') else n
                if self.fns and self.fns[-1][0] == a:
                    continue
                self.fns.append((a, n))
        self.at = [a for a, _ in self.fns]

    def fn(self, a):
        """(start, end, name)"""
        k = bisect.bisect_right(self.at, a) - 1
        if k < 0:
            return None
        return self.fns[k][0], self.fns[k + 1][0] if k + 1 < len(self.fns) else self.fns[k][0] + (1 << 20), self.fns[k][1]

    def loops(self, start, end):
        """(instructions {address: text}, [(header, last)]) of a function"""
        if start in self.code:
            return self.code[start]
        od, ins, back = tool('objdump', 'llvm-objdump'), {}, {}
        if od:
            r = subprocess.run([od, '-d', '--no-show-raw-insn', f'--start-address={start:#x}', f'--stop-address={end:#x}', self.path], capture_output=True, text=True)
            for l in r.stdout.split('\n'):
                m = INSN.match(l)
                if not m or not m.group(2):
                    continue
                a, t = int(m.group(1), 16), re.sub(r'\s+', ' ', m.group(2))
                ins[a] = t
                f = t.split(' ')
                while f and f[0] in ('notrack', 'bnd', 'lock', 'rep', 'repz'):
                    f = f[1:]
                if f and BRANCH.match(f[0]):
                    m = re.search(r'(?:0x)?([0-9a-f]+)(?: <[^>]*>)?(?:\s*[;#/].*)?$', t)
                    if m and start <= int(m.group(1), 16) <= a:
                        h = int(m.group(1), 16)
                        back[h] = max(back.get(h, 0), a)
        out = self.code[start] = (ins, sorted(back.items()))
        return out


def lines(path, slide_base, addrs):
    """{address: [(function, file:line), ...]} innermost first: inlined code named"""
    addrs = sorted(set(addrs))
    if not addrs or not os.path.exists(path):
        return {}
    out = {}
    if MAC and tool('atos'):
        r = subprocess.run([tool('atos'), '-i', '-o', path, '-l', hex(slide_base), *map(hex, addrs)], capture_output=True, text=True)
        groups = [g for g in re.split(r'\n\s*\n', r.stdout.strip())]
        if len(groups) == len(addrs):
            for a, g in zip(addrs, groups):
                fr = []
                for l in g.split('\n'):
                    m = re.match(r'^(.*?) \(in [^)]*\)(?: \(([^()]*:\d+)\))?', l)
                    if m:
                        fr.append((m.group(1), m.group(2) or ''))
                out[a] = fr
        return out
    t = tool('llvm-symbolizer', 'addr2line')
    if not t:
        return {}
    flags = ['--output-style=GNU', '--demangle', '--functions=linkage', '--inlining', '-a', f'--obj={path}'] if 'symbolizer' in t else ['-a', '-i', '-f', '-C', '-e', path]
    r = subprocess.run([t, *flags, *map(hex, addrs)], capture_output=True, text=True)
    cur, name = None, None
    for l in r.stdout.split('\n'):
        if re.match(r'^0x[0-9a-f]+$', l.strip()):
            cur, name = int(l, 16), None
            out[cur] = []
        elif cur is not None and l.strip():
            if name is None:
                name = l.strip()
            else:
                w = re.sub(r' \(discriminator \d+\)$', '', l.strip()).split('/')[-1]
                out[cur].append((name, '' if '?' in w else re.sub(r'^(.*:\d+):\d+$', r'\1', w)))
                name = None
    return out


def mix(texts):
    """what a loop is made of, by instruction class"""
    c = collections.Counter()
    for t in texts:
        m, _, a = t.partition(' ')
        simd = bool(re.search(r'\bv\d+\.|\bq\d+|%[xyz]mm', a))
        c['all'] += 1
        if re.match(r'^(f(add|sub|mul|div|madd|msub|nmadd|nmsub|sqrt|max|min|abs|neg|mla|mls|cvt\w*|rint\w)\b)', m) or re.match(r'^v?(add|sub|mul|div|sqrt|min|max|fn?m\w+)(ss|sd|ps|pd)$', m):
            vec = bool(re.search(r'\bv\d+\.\d+[sdh]', a)) or m.endswith(('ps', 'pd'))
            c['float vector' if vec else 'float one at a time'] += 1
        elif simd and m[:2] not in ('ld', 'st') and 'mov' not in m:
            c['vector'] += 1
        if m in ('udiv', 'sdiv', 'fdiv', 'fsqrt') or re.match(r'^(i?div[lqwb]?|v?(div|sqrt)[sp][sd])$', m):
            c['divisions'] += 1
        if m[:2] == 'ld' or ('(' in a and not m.startswith(('lea', 'j', 'nop')) and a.rstrip().rfind(')') < a.rfind(',')):
            c['loads'] += 1
        if m[:2] == 'st' or (a.rstrip().endswith(')') and 'mov' in m):
            c['stores'] += 1
        if BRANCH.match(m):
            c['branches'] += 1
        if m in ('bl', 'blr', 'call', 'callq'):
            c['calls'] += 1
    return dict(c)


def analyse(rec, top=12):
    images, self_loop, with_loop, fself, fwith, other = {}, collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    hits = collections.defaultdict(collections.Counter)
    place, deep = {}, 0

    def where(pc):
        if pc not in place:
            path, a = rec.find(pc)
            if path is None:
                place[pc] = None
            else:
                im = images.get(path) or images.setdefault(path, Image(path))
                f = im.fn(a)
                mine = path == rec.main or not re.match(r'^(/usr/lib|/System|/lib|linux-vdso|.*/hot_rec\.)', path)
                ls = [(path, h, l) for h, l in im.loops(f[0], f[1])[1] if h <= a <= l] if f and mine else []
                ls.sort(key=lambda x: x[2] - x[1])
                place[pc] = (path, a, f[2] if f else '?', ls, mine, (path, f[0]) if f else (path, 0))
        return place[pc]
    for st, n in rec.stacks.items():
        p = where(st[0])
        if p is None:
            other['?'] += n
            continue
        deep += n * (len(st) > 2)
        fself[p[5]] += n
        if p[3]:
            self_loop[p[3][0]] += n
        for l in p[3]:
            hits[l][p[1]] += n
        if not p[4]:
            other[f'{os.path.basename(p[0])}: {p[2]}'] += n
        seen, fs = set(p[3]), {p[5]}
        for c in st[1:]:
            q = where(c - 1)
            if q and q[4]:
                seen |= set(q[3])
                fs.add(q[5])
        for l in seen:
            with_loop[l] += n
        for f in fs:
            fwith[f] += n
    N = max(1, rec.n)
    rows = []
    for l, n in sorted(with_loop.items(), key=lambda kv: (-self_loop[kv[0]], -kv[1])):
        path, h, last = l
        im = images[path]
        f = im.fn(h)
        ins, _ = im.loops(f[0], f[1])
        inner = [x for x in im.loops(f[0], f[1])[1] if h <= x[0] and x[1] <= last and x != (h, last)]
        body = [t for a, t in ins.items() if h <= a <= last]
        hot = hits[l].most_common(1)[0][0] if hits[l] else h
        rows.append({'image': path, 'function': f[2], 'header': h, 'last': last, 'self': self_loop[l] / N, 'with': n / N, 'samples': n, 'instructions': len(body),
                     'loops_inside': len(inner), 'mix': mix(body), 'hottest': hot, 'limit': 1 / max(1e-9, 1 - n / N) if n < N else math.inf})
    rows = [r for r in rows if r['self'] >= .005 or r['with'] >= .05]
    keep = rows[:top] + [r for r in rows[top:] if r['with'] >= .5][:3]
    for path in {r['image'] for r in keep}:
        base = next((b for b, s, p in rec.images if p == path), 0)
        slide = next((s for b, s, p in rec.images if p == path), 0)
        mine = [r for r in keep if r['image'] == path]
        ad = {a: a + slide if MAC else a for r in mine for a in (r['hottest'], r['header'], r['last'])}
        got = lines(path, base, ad.values())
        for r in mine:
            # the outermost frame must be the function the symbol table names: a linker that drops sections leaves debug lines of dropped code behind
            ok = {a: [f for f in got.get(ad[a]) or [] if f[0] not in ('?', '??')] for a in (r['hottest'], r['header'], r['last'])}
            ok = {a: fr if fr and bare(fr[-1][0]) == bare(r['function']) else [] for a, fr in ok.items()}
            fr = ok[r['hottest']]
            r['chain'] = [list(x) for x in fr]
            r['where'] = next((w for _, w in fr if w), '')
            src = [w for a in (r['header'], r['last']) for _, w in ok[a][-1:]]
            r['at'] = src[0] if src and src[0] else r['where']
    fns = [{'function': images[p].fn(a)[2] if images[p].fn(a) else '?', 'image': os.path.basename(p), 'self': fself[(p, a)] / N, 'with': n / N}
           for (p, a), n in fwith.most_common(200)]
    return {'samples': rec.n, 'lost': rec.lost, 'wall': rec.wall, 'cpu': rec.cpu, 'callers_seen': deep / N, 'loops': keep, 'more': len(rows) - len(keep),
            'rest_self': 1 - sum(r['self'] for r in keep), 'functions': fns[:40], 'libraries': [(k, v / N) for k, v in other.most_common(8)]}


def bare(n):
    """the name without what a compiler adds to a copy of a function"""
    return re.split(r'\.| \[clone', short(n))[0]


def times(x):
    return 'no limit' if x == math.inf or x > 999 else f'{x:.2f}x' if x < 10 else f'{x:.0f}x'


def advice(r):
    m, out = r['mix'], []
    n = max(1, m.get('all', 1))
    if m.get('float one at a time', 0) >= max(2, .15 * n) and not m.get('float vector'):
        out.append('floating-point numbers one at a time: a compiler keeps the order of a sum, so look for work next to it that is independent (santa indep)')
    if m.get('divisions'):
        out.append(f'{m["divisions"]} division(s) or roots in the loop (santa magic, santa sdiv; a square root that only feeds a comparison can go)')
    if m.get('calls') and r['with'] > 1.5 * r['self'] and not r['loops_inside']:
        out.append('most of its time is in what it calls')
    return out


def show(r, cmd, log=print):
    err = lambda p: 100 * max(1.96 * math.sqrt(p * (1 - p) / max(1, r['samples'])), 3 / max(1, r['samples']))  # noqa: E731
    log(f'{cmd}: {r["wall"]:.2f} s, {r["cpu"]:.2f} s of processor time, {r["samples"]:,} samples')
    if r['wall'] and r['cpu'] < .7 * r['wall']:
        log(f'  It waits {1 - r["cpu"] / r["wall"]:.0%} of the time (files, locks, other programs): faster loops cannot help with that part.')
    if r['samples'] < 400:
        log('  Few samples: give the program more work, or --every 250, before trusting small differences.')
    if r['lost']:
        log(f'  {r["lost"]:,} samples did not fit: use a larger --every.')
    if r['callers_seen'] < .3 and any(x['mix'].get('calls') for x in r['loops']):
        log('  Callers are mostly unknown (no frame pointers), so "with" leaves out called functions: build with -fno-omit-frame-pointer.')
    log('')
    log('   self    with    limit   loop')
    for x in r['loops']:
        ch = x.get('chain') or []
        name = ch[0][0] if ch else x['function']
        inl = f', inlined into {short(x["function"])}' if len(ch) > 1 and short(ch[0][0]) != short(x['function']) else ''
        log(f'  {100 * x["self"]:5.1f}%  {100 * x["with"]:5.1f}%  {times(x["limit"]):>8}  {short(name)}{inl}  {x.get("at") or hex(x["header"])}'
            f'  ({x["instructions"]} instructions{", " + str(x["loops_inside"]) + " loops inside" if x["loops_inside"] else ""})')
        if x['self'] >= .1:
            for a in advice(x):
                log(f'                            {a}')
    if r['loops']:
        log(f'  Shares are good to about {err(r["loops"][0]["self"]):.1f} points. Everything not listed: {100 * max(0, r["rest_self"]):.1f}% of the time.')
    if r['loops'] and r['loops'][0]['self'] < .25:
        log('  No single loop dominates. By function, with what it calls: ' + ', '.join(f'{short(f["function"])} {100 * f["with"]:.0f}%' for f in r['functions'] if f['with'] < .9 and f['with'] >= .05)[:600])
    if r['libraries'] and r['libraries'][0][1] >= .02:
        log('  In libraries: ' + ', '.join(f'{short(k)} {100 * v:.1f}%' for k, v in r['libraries'] if v >= .01))


def short(n):
    """a C++ name without its arguments and template parameters"""
    out, d = [], 0
    n = re.sub(r'\boperator(<<|>>|<=|>=|<|>|\(\))', lambda m: 'operator' + m.group(1).replace('<', '\1').replace('>', '\2').replace('(', '\3').replace(')', '\4'), n)
    for ch in n:
        if ch in '<(':
            d += 1
        elif ch in '>)':
            d -= 1
        elif not d:
            out.append(ch)
    return ''.join(out).replace('\1', '<').replace('\2', '>').replace('\3', '(').replace('\4', ')').replace(' const', '').strip()[:90] or n[:90]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog='santa hot', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--top', type=int, default=12)
    ap.add_argument('--every', type=int, default=1000, metavar='US', help='microseconds between samples (default 1000)')
    ap.add_argument('--json')
    ap.add_argument('--keep', help='save the recording here')
    ap.add_argument('--read', help='read this recording instead of running')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    if not cmd and not a.read:
        ap.print_help()
        return 2
    if a.read:
        text, rc = open(a.read).read(), 0
    else:
        text, rc = record(cmd, a.every)
    if a.keep:
        open(a.keep, 'w').write(text)
    rec = Recording(text)
    if not rec.n:
        print(f'santa hot: no samples in {rec.wall:.3f} s: give the program more work')
        return 1
    r = analyse(rec, a.top)
    show(r, ' '.join([os.path.basename((cmd or [rec.main])[0]), *cmd[1:]])[:100])
    if rc:
        print(f'  WARNING: the program ended with {ended(rc)}: the shares may be those of a run that broke off early.')
    if a.json:
        json.dump({**r, 'command': cmd}, open(a.json, 'w'), indent=1, default=str)
    return 0


if __name__ == '__main__':
    sys.exit(main())
