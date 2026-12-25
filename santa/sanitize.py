"""santa sanitize: build a C kernel with AddressSanitizer and UndefinedBehaviorSanitizer, run it, and report
each distinct finding once (N16). This is how Day 6's `init_tab` shift by 64, its `t[-1]` test write, its
buffer overflow past 65,279 bytes and Day 4's signed-overflow checksum were found.

Fortify. Distributions build with _FORTIFY_SOURCE, whose checks abort with "*** buffer overflow detected ***"
before ASan can say where: dogfooding on Day 5's plain C found a stack overflow that way, with no location.
The build turns fortify off so ASan reports it (with the line), and a fortify or stack-protector abort that
still happens is reported as a finding of its own.

Known false alarm: GCC's ASan at -O1 and above can fault on a 64-byte stack array loaded with an aligned
AVX-512 move (ASan moves the array; the load assumed its alignment). Reported as `asan-alignment?`; a static
table avoids it.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

PAT = re.compile(r'(?P<file>[^\s:]+\.(?:c|h|S)):(?P<line>\d+):(?P<col>\d+): runtime error: (?P<msg>.*)')
ASAN = re.compile(r'ERROR: AddressSanitizer: (?P<kind>[\w-]+)')
ABORT = re.compile(r'\*\*\* (?P<what>buffer overflow detected|stack smashing detected) \*\*\*')
FRAME = re.compile(r'#\d+ 0x[0-9a-f]+ in (?P<fn>\S+) (?P<loc>\S+)')


def build(src, extra=(), cc=None, opt='-O1'):
    cc = cc or shutil.which('gcc') or shutil.which('cc')
    out = os.path.join(tempfile.mkdtemp(prefix='santa_san_'), 'a.out')
    host = []
    import platform as _pf
    if _pf.system() == 'Linux' and _pf.machine() in ('aarch64', 'arm64') and not any(
            f.startswith(('-march', '-mcpu')) for f in extra):
        # the solvers use the host's extensions (dotprod: vdotq_u32); gcc's aarch64 default has none of them
        # (santa all on the Mac's Linux VM, 2026-12-14). AI-assisted (Claude), human review required.
        # gcc's -mcpu=native does not know Apple cores (a VM on an M2): name the extensions the CPU reports
        feats = ''
        try:
            feats = open('/proc/cpuinfo').read()
        except OSError:
            pass
        host = ['-march=armv8.2-a+dotprod'] if re.search(r'\basimddp\b', feats) else ['-mcpu=native']
    cmd = [cc, opt, '-g', '-std=c11', '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
           '-U_FORTIFY_SOURCE', '-D_FORTIFY_SOURCE=0', *host, *extra, '-o', out,
           src, '-lm']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError('build failed:\n' + r.stderr[-2000:])
    return out


def run(exe, args=(), timeout=900):
    env = dict(os.environ, ASAN_OPTIONS='detect_leaks=0:halt_on_error=0:allocator_may_return_null=1', UBSAN_OPTIONS='print_stacktrace=0')
    r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout, r.stderr


def findings(stderr):
    seen, out = set(), []
    for m in PAT.finditer(stderr):
        key = (m['file'], m['line'])
        if key not in seen:
            seen.add(key)
            out.append(('ubsan', f"{m['file']}:{m['line']}", m['msg'].strip()))
    for m in ASAN.finditer(stderr):
        rest = stderr[m.end():]
        loc = '?'
        for f in FRAME.finditer(rest[:4000]):          # the first frame in the user's code, not libc's
            loc_ = f['loc']                             # skip libc and the sanitizer's own interceptors
            if not (loc_.startswith(('/usr/', '../', '(')) or 'libsanitizer' in loc_ or 'compiler-rt' in loc_):
                loc = f['loc']
                break
        kind = m['kind']
        if kind == 'SEGV' and 'loadu_si512' in rest[:600]:
            kind = 'asan-alignment? (see the module note)'
        out.append(('asan', loc, kind))
    for m in ABORT.finditer(stderr):
        out.append(('abort', '?', m['what'] + ' (fortify / stack protector: no location; rebuild without them)'))
        break
    return out


VARIANTS = (('no-final-newline', lambda b: b.rstrip(b'\n')), ('crlf', lambda b: b.replace(b'\n', b'\r\n')),
            ('first-half', lambda b: b[:len(b) // 2]), ('empty', lambda b: b''),
            ('one-line', lambda b: b.split(b'\n')[0] + b'\n'), ('trailing-blank-lines', lambda b: b + b'\n\n'))
def mutations(b, count, seed=1):
    """Puzzle-aware edits of an input: keep its alphabet and line shape (a digit becomes another digit, a symbol
    another symbol already in the input, two lines swap, a line is dropped or doubled, a number grows), so the
    program gets past its parser and into the solver. Yields (name, bytes)."""
    import random
    r = random.Random(seed)
    lines = b.split(b'\n')
    syms = sorted({c for c in b if not chr(c).isalnum() and c not in b'\r\n'}) or [ord('.')]
    alpha = sorted({c for c in b if chr(c).isalpha()})
    for k in range(count):
        L = list(lines)
        nonempty = [i for i, l in enumerate(L) if l] or [0]
        i = r.choice(nonempty)
        kind = r.choice(('digit', 'symbol', 'letter', 'swap', 'drop', 'double', 'bignum'))
        l = bytearray(L[i])
        if kind == 'digit' and any(48 <= c <= 57 for c in l):
            j = r.choice([j for j, c in enumerate(l) if 48 <= c <= 57]); l[j] = r.choice(b'0123456789')
        elif kind == 'symbol' and any(c in syms for c in l):
            j = r.choice([j for j, c in enumerate(l) if c in syms]); l[j] = r.choice(syms)
        elif kind == 'letter' and alpha and any(c in alpha for c in l):
            j = r.choice([j for j, c in enumerate(l) if c in alpha]); l[j] = r.choice(alpha)
        elif kind == 'swap' and len(nonempty) > 1:
            j = r.choice(nonempty); L[i], L[j] = L[j], L[i]; l = bytearray(L[i])
        elif kind == 'drop' and len(nonempty) > 1:
            del L[i]; yield f'mut{k}-drop', b'\n'.join(L); continue
        elif kind == 'double':
            L.insert(i, bytes(l))
        elif kind == 'bignum' and any(48 <= c <= 57 for c in l):
            j = max(j for j, c in enumerate(l) if 48 <= c <= 57); l[j + 1:j + 1] = b'9' * r.choice((3, 9, 18))
        else:
            kind = 'symbol'
            if l:
                j = r.randrange(len(l)); l[j] = r.choice(syms)
        L[i] = bytes(l)
        yield f'mut{k}-{kind}', b'\n'.join(L)


SAME = ('no-final-newline', 'crlf', 'trailing-blank-lines')     # inputs that must give the same answers


def each(src, inputs, extra=(), cc=None, variants=False, args=(), mutate=0, timeout=900):
    """Run src under the sanitizers on every input (and, with variants, on edits of the first one), and plain at
    -O0 and -O2: [(input name, [findings], [notes])]. Notes: outputs that differ between the three builds, an
    answer that a harmless edit (no final newline, CRLF, blank lines) changed, exit codes other than 0 and 1."""
    import re as _re
    cc = cc or shutil.which('gcc') or shutil.which('cc')
    san = build(src, extra, cc)
    d = tempfile.mkdtemp(prefix='santa_each_')
    plain = {}
    for o in ('-O0', '-O2'):
        exe = os.path.join(d, 'p' + o)
        r = subprocess.run([cc, o, '-std=c11', *extra, '-o', exe, src, '-lm'], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        plain[o] = exe
    todo = [(os.path.basename(p), p) for p in inputs]
    if variants and inputs:
        b = open(inputs[0], 'rb').read()
        for name, f in VARIANTS:
            p = os.path.join(d, name + '.txt')
            open(p, 'wb').write(f(b))
            todo.append((name, p))
    if mutate and inputs:
        for name, mb in mutations(open(inputs[0], 'rb').read(), mutate):
            p = os.path.join(d, name + '.txt')
            open(p, 'wb').write(mb)
            todo.append((name, p))
    strip = lambda t: _re.sub(r'[\d.]+\s*(ns|cycles)\b|(ns per run|ns|cycles)\s*[\d.]+', '', t).strip()   # timings
    out, base = [], None
    for name, p in todo:
        try:
            rc, so, se = run(san, [p, *args], timeout=timeout)
            o0 = subprocess.run([plain['-O0'], p, *args], capture_output=True, text=True, timeout=timeout)
            o2 = subprocess.run([plain['-O2'], p, *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            out.append((name, [], [f'no answer in {timeout} s (a loop that never ends?)']))
            continue
        notes = []
        if not strip(so) == strip(o0.stdout) == strip(o2.stdout):
            notes.append('outputs differ between -O0, -O2 and the sanitized build')
        if base is None:
            base = strip(o0.stdout)
        elif name in SAME and strip(o0.stdout) != base:
            notes.append(f'answers changed by a harmless edit: {strip(o0.stdout)[:80]!r}')
        if o0.returncode not in (0, 1):
            notes.append(f'exit {o0.returncode}')
        out.append((name, findings(se), notes))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='santa sanitize', description=__doc__.split('\n\n')[0])
    p.add_argument('src')
    p.add_argument('args', nargs='*')
    p.add_argument('--cflag', action='append', default=[])
    p.add_argument('--opt', default='-O1')
    p.add_argument('--each', nargs='+', metavar='INPUT', help='run on every INPUT (the program\'s first argument), '
                   'and compare with plain -O0 and -O2 builds; args given before --each follow each input '
                   '(santa sanitize 01/bench/ref.c 1 --each 01/input.txt ...)')
    p.add_argument('--variants', action='store_true', help='with --each: also edits of the first input (no final '
                   'newline, CRLF, half, empty, one line, blank lines)')
    p.add_argument('--mutate', type=int, default=0, metavar='N', help='with --each: also N puzzle-aware mutations '
                   'of the first input (digits, symbols, swapped/dropped/doubled lines, long numbers); a mutated '
                   'input may change the answer, so only crashes, sanitizer findings and hangs count')
    p.add_argument('--timeout', type=float, default=900, help='seconds per run (default 900)')
    a = p.parse_args(argv)
    if a.each:
        bad = 0
        for name, fs, notes in each(a.src, a.each, a.cflag, variants=a.variants, args=a.args, mutate=a.mutate,
                                    timeout=a.timeout):
            msg = '; '.join([f'{k} {l}: {m}' for k, l, m in fs] + notes)
            bad += bool(msg)
            print(f'  {name:28s} ' + (msg or 'clean'))
        print(f'{bad} of the runs had findings' if bad else 'clean on every input')
        return 1 if bad else 0
    exe = build(a.src, a.cflag, opt=a.opt)
    rc, out, err = run(exe, a.args)
    fs = findings(err)
    for kind, loc, msg in fs:
        print(f'  {kind:5s} {loc}: {msg}')
    print(f'{len(fs)} distinct finding(s); exit code {rc}' if fs else f'clean (exit code {rc})')
    return 1 if fs else 0


if __name__ == '__main__':
    sys.exit(main())
