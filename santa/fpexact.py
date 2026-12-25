"""AI-assisted (Claude), human review required.

santa fpexact: prove a floating-point closed form equals an integer step function on a whole range.

Day 8 found the step n(q) (the smallest n with n(n + 1)/2 > q) as floor((sqrt(8q + 1) + 1) / 2) in IEEE double,
and needed it exact for every q below 2^51: far too many to try one by one. The argument that made it a
proof: the formula is non-decreasing in q (every IEEE operation rounds monotonically, and the formula only
combines q with sqrt, addition, multiplication by positive constants, fused multiply-adds with positive
multipliers, floor and conversions). The true function is a step function, constant n on [lo(n), lo(n + 1)).
A non-decreasing function that equals n at both ends of that interval equals n everywhere in it. So it is
enough to check two points per interval: 67 million for Day 8's range, about a second in C.

    santa fpexact day8-step                    # the preset: Day 8's step below 2^51 (and where it first fails)
    santa fpexact day8-step-fused              # the same with (s + 1) / 2 as fma(s, 0.5, 0.5)
    santa fpexact isqrt --bits 52              # floor(sqrt(q)) from the double sqrt: fails just below 2^52
    santa fpexact --formula '(uint64_t)cbrt((double)q)' --lo 'n * n * n' --n0 0 --bits 40

--formula is a C expression in `q` (uint64_t) giving the formula's integer; --lo is a C expression in `n`
(uint64_t) giving the smallest q where the true value is n (strictly increasing). The tool writes and
compiles one C file (no -ffast-math), checks both ends of every interval that starts below 2^bits, and
then looks for the first interval past the bound where the formula is wrong. Without a C compiler (in a
browser) the same checks run on numpy, chunk by chunk, with the formula translated from its C (casts, sqrt, cbrt,
floor, ceil, trunc, integer and double arithmetic): IEEE double operations and a correctly rounded sqrt, as in
the C build, so the same intervals pass and fail; fma has no numpy form and still needs the compiler.

Evidence: "tested exhaustively at the interval ends"; complete given monotonicity. The tool checks that
the formula uses only operations that keep it non-decreasing (a list, below) and says so when it can't
tell; it also samples q and q + 1 at random as a second, weaker check of monotonicity.

With --prove (z3; santa/fpsmt.py) monotonicity is proved instead of linted and sampled. First by structure: every
IEEE operation rounds monotonically, so the formula is non-decreasing if each node is, with side conditions (no
uint64_t wraparound, non-negative operands where needed, a cast below 2^64) decided at the two ends of the range;
the lint misses wraparound, which this catches. Failing that, by z3 floating point directly: one query per binade
of q for f(q) > f(q + 1), each with --timeout seconds. A binade that times out leaves the claim "sampled", never
"proved". With the ends checked exhaustively, a proof makes the claim "proved".
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

PRESETS = {
    'day8-step': dict(formula='(uint64_t)((sqrt((double)(8 * q + 1)) + 1.0) * 0.5)', lo='(n - 1) * n / 2',
                      n0=1, bits=51, doc='Day 8: the smallest n with n(n + 1)/2 > q'),
    'day8-step-fused': dict(formula='(uint64_t)fma(sqrt((double)(8 * q + 1)), 0.5, 0.5)', lo='(n - 1) * n / 2',
                            n0=1, bits=51, doc='Day 8, with (s + 1)/2 as one fused multiply-add'),
    'isqrt': dict(formula='(uint64_t)sqrt((double)q)', lo='n * n', n0=0, bits=52,
                  doc='floor(sqrt(q)) from the double square root'),
}

# Operations that keep a formula non-decreasing in q when q enters with a non-negative coefficient.
MONOTONE = {'sqrt', 'cbrt', 'floor', 'ceil', 'trunc', 'fma', 'log2', 'log', 'exp', 'exp2', 'double',
            'uint64_t', 'int64_t', 'float', 'q', 'u', 'ULL', 'UL', 'LL', 'L', 'e'}


def monotone_lint(formula):
    """(True, '') if the formula uses only +, *, / by constants and the functions above; else (False, why).
    A '-' is allowed only inside a numeric constant (1e-3); a '/' only before a constant."""
    s = re.sub(r'__builtin_', '', formula)
    for w in re.findall(r'[A-Za-z_]\w*', s):
        if w not in MONOTONE:
            return False, f'unknown name {w!r}'
    if re.search(r'(?<![eE])-', s):
        return False, "a '-' (subtraction can reverse the order)"
    if re.search(r'/\s*[(A-Za-z_]', s):
        return False, "a '/' by something not a constant"
    if re.search(r'fma\s*\([^,]*,\s*-', s):
        return False, 'fma with a negative multiplier'
    return True, ''


C = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint64_t f(uint64_t q) { return (uint64_t)(%(formula)s); }
static uint64_t lo(uint64_t n) { return (uint64_t)(%(lo)s); }
static uint64_t rng = 88172645463325252ULL;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
int main(int argc, char **argv)
{
    int bits = atoi(argv[1]);
    uint64_t n0 = strtoull(argv[2], 0, 10), beyond = strtoull(argv[3], 0, 10), samples = strtoull(argv[4], 0, 10);
    uint64_t bound = bits >= 64 ? UINT64_MAX : 1ULL << bits, n, bad = 0, first = 0, firstq = 0, fq = 0;
    for (n = n0; lo(n) < bound; n++) {
        uint64_t a = lo(n), b = lo(n + 1) - 1;
        if (b >= bound) b = bound - 1;
        uint64_t fa = f(a), fb = f(b);
        if (fa != n || fb != n) {
            if (!bad++) { first = n; firstq = fa != n ? a : b; fq = fa != n ? fa : fb; }
        }
    }
    printf("intervals %%llu\n", (unsigned long long)(n - n0));
    printf("last_q %%llu\n", (unsigned long long)(bound - 1));
    printf("failures %%llu\n", (unsigned long long)bad);
    if (bad) printf("first_failure n=%%llu q=%%llu f=%%llu\n", (unsigned long long)first, (unsigned long long)firstq, (unsigned long long)fq);
    for (uint64_t m = n; m < n + beyond; m++) {
        uint64_t a = lo(m), b = lo(m + 1) - 1;
        if (lo(m + 1) <= a) break;                           /* lo overflowed */
        if (f(a) != m || f(b) != m) {
            uint64_t q = f(a) != m ? a : b;
            printf("beyond n=%%llu q=%%llu log2q=%%.2f\n", (unsigned long long)m, (unsigned long long)q, log2((double)q));
            break;
        }
    }
    uint64_t down = 0;
    for (uint64_t i = 0; i < samples; i++) {
        uint64_t q = rnd() %% (bound - 1);
        if (f(q + 1) < f(q)) down++;
    }
    printf("sampled_decreases %%llu of %%llu\n", (unsigned long long)down, (unsigned long long)samples);
    return bad != 0;
}
'''


# ---------------------------------------------------------------- the check on numpy, without a C compiler

class CExpr:
    """a C expression of the formulas' subset (+ - * / %, casts to uint64_t/int64_t/double, sqrt cbrt floor ceil
    trunc, integer and floating constants, one variable) as a numpy function, with C's types: an integer
    expression is uint64 (wrapping), a double one float64, and '/' between integers is integer division"""
    FUN = {'sqrt': 'sqrt', 'cbrt': 'cbrt', 'floor': 'floor', 'ceil': 'ceil', 'trunc': 'trunc'}
    TOK = re.compile(r'\s*(?:(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\.\d+)|(0[xX][0-9a-fA-F]+|\d+)(?:[uUlL]*)|'
                     r'([A-Za-z_]\w*)|(.))')

    def __init__(self, text, var):
        self.t = [m.groups() for m in self.TOK.finditer(text.replace('__builtin_', '')) if any(m.groups())]
        self.i, self.var = 0, var
        code, self.ty = self.expr()
        if self.i != len(self.t):
            raise ValueError(f'cannot read the formula past token {self.i}: {text}')
        self.code = code

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None, None, None)

    def take(self, ch=None):
        tok = self.peek()
        if ch is not None and tok[3] != ch:
            raise ValueError(f'expected {ch!r}')
        self.i += 1
        return tok

    def expr(self):
        a, ta = self.term()
        while self.peek()[3] in ('+', '-'):
            op = self.take()[3]
            b, tb = self.term()
            a, ta = self.arith(a, ta, op, b, tb)
        return a, ta

    def term(self):
        a, ta = self.unary()
        while self.peek()[3] in ('*', '/', '%'):
            op = self.take()[3]
            b, tb = self.unary()
            a, ta = self.arith(a, ta, op, b, tb)
        return a, ta

    @staticmethod
    def arith(a, ta, op, b, tb):
        if ta == 'd' or tb == 'd':
            return f'({_d(a, ta)} {op} {_d(b, tb)})', 'd'
        return f'({a} {"//" if op == "/" else op} {b})', 'u'

    def unary(self):
        fl, it, name, ch = self.peek()
        if ch == '(' and self.i + 2 < len(self.t) and self.t[self.i + 1][2] in ('uint64_t', 'int64_t', 'double', 'float') \
                and self.t[self.i + 2][3] == ')':
            self.i += 1
            cast = self.take()[2]
            self.take(')')
            x, tx = self.unary()
            if cast in ('double', 'float'):
                return _d(x, tx), 'd'
            return (f'{x}.astype(np.uint64)' if tx == 'd' else x), 'u'
        if ch == '(':
            self.take()
            x, tx = self.expr()
            self.take(')')
            return x, tx
        if ch == '-':
            self.take()
            x, tx = self.unary()
            return f'(-{x})' if tx == 'd' else f'(np.uint64(0) - {x})', tx
        if fl is not None:
            self.take()
            return f'np.float64({fl})', 'd'
        if it is not None:
            self.take()
            return f'np.uint64({int(it, 0)})', 'u'
        if name == self.var:
            self.take()
            return 'X', 'u'
        if name in self.FUN:
            self.take()
            self.take('(')
            x, tx = self.expr()
            self.take(')')
            return f'np.{self.FUN[name]}({_d(x, tx)})', 'd'
        if name == 'fma':
            raise ValueError('fma has no numpy form: this formula needs a C compiler (--cc)')
        raise ValueError(f'unsupported in the formula: {name or ch}')

    def __call__(self, x):
        import numpy as np
        with np.errstate(over='ignore', invalid='ignore'):
            v = eval(self.code, {'np': np, 'X': x})
        return v.astype(np.uint64) if self.ty == 'd' else v


def _d(x, t):
    return x if t == 'd' else f'{x}.astype(np.float64)'


def run_numpy(formula, lo, n0=0, bits=51, beyond=1 << 30, samples=1 << 20, chunk=1 << 22):
    """run()'s check on numpy, with the same results"""
    import numpy as np
    f, L = CExpr(formula, 'q'), CExpr(lo, 'n')
    u = np.uint64
    bound = (1 << 64) - 1 if bits >= 64 else 1 << bits
    lo1 = lambda n: int(L(np.array([n], dtype=u))[0])
    hi = max(n0, 1)                                  # the first n with lo(n) >= bound
    while lo1(hi) < bound and lo1(hi * 2) > lo1(hi):
        hi *= 2
    a_, b_ = n0, hi
    while a_ < b_:
        m = (a_ + b_) // 2
        if lo1(m) < bound:
            a_ = m + 1
        else:
            b_ = m
    n_end = a_
    out = {'intervals': n_end - n0, 'failures': 0, 'first': None, 'beyond': None, 'sampled_decreases': 0,
           'bits': bits, 'last_q': bound - 1, 'engine': 'numpy'}
    for s in range(n0, n_end, chunk):
        ns = np.arange(s, min(s + chunk, n_end), dtype=u)
        a = L(ns)
        b = np.minimum(L(ns + u(1)) - u(1), u(bound - 1))
        fa, fb = f(a), f(b)
        bad = (fa != ns) | (fb != ns)
        k = int(bad.sum())
        if k and out['first'] is None:
            j = int(np.argmax(bad))
            q = a[j] if fa[j] != ns[j] else b[j]
            out['first'] = (int(ns[j]), int(q), int(fa[j] if fa[j] != ns[j] else fb[j]))
        out['failures'] += k
    for s in range(n_end, n_end + beyond, chunk):
        ns = np.arange(s, min(s + chunk, n_end + beyond), dtype=u)
        a, b1 = L(ns), L(ns + u(1))
        ok = b1 > a                                  # lo overflowed past here
        stop = int(np.argmin(ok)) if not ok.all() else len(ns)
        ns, a, b = ns[:stop], a[:stop], b1[:stop] - u(1)
        bad = (f(a) != ns) | (f(b) != ns)
        if bad.any():
            j = int(np.argmax(bad))
            q = int(a[j] if f(a[j:j + 1])[0] != ns[j] else b[j])
            out['beyond'] = (int(ns[j]), q, round(float(np.log2(float(q))), 2))   # as the C build prints it
            break
        if stop < chunk:
            break
    rng = np.random.default_rng(88172645463325252)
    q = rng.integers(0, bound - 1, size=samples, dtype=u)
    out['sampled_decreases'] = int((f(q + u(1)) < f(q)).sum())
    out['monotone'] = monotone_lint(formula)
    return out


def run(formula, lo, n0=0, bits=51, beyond=1 << 30, samples=1 << 20, cc=None, flags=('-O2',)):
    """Write, build and run the check. Returns a dict: intervals, failures, first (n, q, f) or None,
    beyond (n, q, log2 q) or None, sampled_decreases, monotone (lint verdict and reason). Without a C
    compiler: run_numpy, the same check on numpy."""
    cc = cc or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not cc:
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise RuntimeError('no C compiler, and no numpy for the check without one') from None
        return run_numpy(formula, lo, n0, bits, beyond, samples)
    with tempfile.TemporaryDirectory() as d:
        src, exe = os.path.join(d, 'fpexact.c'), os.path.join(d, 'fpexact')
        open(src, 'w').write(C % {'formula': formula, 'lo': lo})
        b = subprocess.run([cc, *flags, '-o', exe, src, '-lm'], capture_output=True, text=True)
        if b.returncode:
            raise RuntimeError(b.stderr[-2000:])
        r = subprocess.run([exe, str(bits), str(n0), str(beyond), str(samples)], capture_output=True, text=True)
    out = {'intervals': 0, 'failures': 0, 'first': None, 'beyond': None, 'sampled_decreases': 0, 'bits': bits}
    for l in r.stdout.splitlines():
        k, _, v = l.partition(' ')
        if k in ('intervals', 'failures', 'last_q'):
            out[k] = int(v)
        elif k == 'first_failure':
            kv = dict(x.split('=') for x in v.split())
            out['first'] = (int(kv['n']), int(kv['q']), int(kv['f']))
        elif k == 'beyond':
            kv = dict(x.split('=') for x in v.split())
            out['beyond'] = (int(kv['n']), int(kv['q']), float(kv['log2q']))
        elif k == 'sampled_decreases':
            out['sampled_decreases'] = int(v.split()[0])
    out['monotone'] = monotone_lint(formula)
    return out


def prove(formula, bits, timeout_s=30, log=None):
    """monotonicity on q < 2^bits: {'verdict': 'proved' | 'counterexample' | 'sampled', 'how': ..., 'q': ...}"""
    from . import fpsmt
    ok, why = fpsmt.prove_monotone(formula, bits)
    if ok:
        return {'verdict': 'proved', 'how': 'by structure: monotone IEEE rounding, side conditions checked at the ends'}
    try:
        f = fpsmt.c_formula(formula)
    except fpsmt.Unsupported as e:
        return {'verdict': 'sampled', 'how': f'structure: {why}; z3: {e}'}
    v, x = fpsmt.find_decrease(f, bits, int(timeout_s * 1000), log=log)
    if v == 'proved':
        return {'verdict': 'proved', 'how': f'by z3 floating point, binade by binade (structure: {why})'}
    if v == 'counterexample':
        return {'verdict': 'counterexample', 'q': x, 'how': f'z3 floating point found f({x}) > f({x + 1}) '
                                                            f'(structure: {why})'}
    return {'verdict': 'sampled', 'how': f'structure: {why}; z3 timed out on {len(x)} binade(s), first [{x[0][0]}, '
                                         f'{x[0][1]})'}


def report(res):
    lines = []
    ok, why = res['monotone']
    if res['failures']:
        n, q, f = res['first']
        lines.append(f'WRONG below 2^{res["bits"]}: {res["failures"]} intervals; first at n = {n}: q = {q} gives {f}')
    else:
        lines.append(f'exact for every q < 2^{res["bits"]}: both ends of all {res["intervals"]:,} intervals checked'
                     + ('' if ok else f' (but monotonicity is not established: {why}; this is then only a test)')
                     + (' (on numpy: no C compiler here; the same IEEE double operations)' if res.get('engine') == 'numpy' else ''))
    if res['beyond']:
        n, q, l2 = res['beyond']
        lines.append(f'first failure above: n = {n}, q = {q} (about 2^{l2:.2f})')
    else:
        lines.append('no failure found above, within the intervals searched')
    lines.append(f'monotonicity: {"by the operations used" if ok else "NOT established: " + why}; '
                 f'random q, q + 1 pairs that decrease: {res["sampled_decreases"]}')
    pr = res.get('prove')
    if pr:
        lines.append(f'--prove: monotonicity {pr["verdict"].upper()}, {pr["how"]}')
        if pr['verdict'] == 'proved' and not res['failures']:
            lines.append(f'evidence: proved (every q < 2^{res["bits"]}: interval ends exhaustively, monotone by proof)')
        elif pr['verdict'] == 'counterexample':
            lines.append('evidence: not exact as argued; the formula decreases (see the q above)')
        elif not res['failures']:
            lines.append('evidence: sampled (monotonicity not proved)')
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(prog='santa fpexact', description=__doc__.split('\n\n')[1])
    p.add_argument('preset', nargs='?', choices=sorted(PRESETS))
    p.add_argument('--formula')
    p.add_argument('--lo')
    p.add_argument('--n0', type=int)
    p.add_argument('--bits', type=int)
    p.add_argument('--beyond', type=int, default=1 << 30, help='intervals to search past the bound for the first failure')
    p.add_argument('--cc')
    p.add_argument('--list', action='store_true')
    p.add_argument('--prove', action='store_true', help='prove monotonicity with z3 (santa/fpsmt.py) instead of sampling')
    p.add_argument('--timeout', type=float, default=30, help='--prove: seconds per binade query')
    a = p.parse_args(argv)
    if a.list or not (a.preset or (a.formula and a.lo)):
        for k, v in PRESETS.items():
            print(f'{k:16} {v["doc"]}: {v["formula"]}  (lo(n) = {v["lo"]}, q < 2^{v["bits"]})')
        return 0
    spec = dict(PRESETS[a.preset]) if a.preset else {'n0': 0, 'bits': 51}
    for k in ('formula', 'lo', 'n0', 'bits'):
        if getattr(a, k) is not None:
            spec[k] = getattr(a, k)
    res = run(spec['formula'], spec['lo'], spec['n0'], spec['bits'], a.beyond, cc=a.cc)
    if a.prove:
        res['prove'] = prove(spec['formula'], spec['bits'], a.timeout)
    print(f'santa fpexact: {spec["formula"]}  against lo(n) = {spec["lo"]}')
    for l in report(res):
        print('  ' + l)
    return 1 if res['failures'] or (res.get('prove') or {}).get('verdict') == 'counterexample' else 0


if __name__ == '__main__':
    sys.exit(main())
