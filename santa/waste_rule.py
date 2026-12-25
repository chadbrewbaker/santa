"""santa waste rule: may a loop over an ascending list stop early, or drop equal neighbours? Proved by z3, then written as C.
AI-assisted (Claude), human review required.

    python3 -m santa waste rule 'If(v <= k, v*m + a, v)' --hi 9999 [--lo 0] [--width 16] [--params k=0:9999,m=1:1000,a=0:9999] \\
        [--where 'k*m + a <= 9999'] [--sink-forgets] [--name press] [--emit OUT.c] [--bench]

The loop takes an ascending list of v, computes w = f(v) for each, and passes on the w that differ from v (a search level, a filter,
a relaxation step). f is written in Python syntax: + - * & | ^ ~ << >> // % on unsigned values of the width, comparisons, If(c, a, b), min,
max. Parameters may have any value in their range (default: all).

    stop       f is If(c, x, v) (or If(c, v, x)): once c fails it fails for every larger v, so the loop may end there. Found by a
               binary search, no test per step. Or c holds from some point on: start there.
    neighbours f never decreases (or never increases) where it changes v: equal results are next to each other, and one is
               enough when what follows only marks or sets. Say so with --sink-forgets. The loop itself gets slower by the extra
               comparison: the gain is in what follows, so the share of results dropped is printed.

Each is a statement about all v, w and parameters, proved or refuted with the values that break it. That the list ascends is the caller's
to know: the generated C has it as a comment, and an assert unless NDEBUG.
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile

OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.BitAnd: '&', ast.BitOr: '|', ast.BitXor: '^', ast.LShift: '<<', ast.RShift: '>>',
       ast.FloorDiv: '/', ast.Mod: '%'}
CMP = {ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}


def parse(text):
    try:
        return ast.parse(text.strip(), mode='eval').body
    except SyntaxError as e:
        raise SystemExit(f'santa waste rule: {text!r}: {e.msg}')


def names(e):
    return {n.id for n in ast.walk(e) if isinstance(n, ast.Name)} - {'If', 'min', 'max'}


def bad(e):
    raise SystemExit(f'santa waste rule: not supported in an expression: {ast.unparse(e)}')


def to_z3(e, env, W):
    import z3
    go = lambda x: to_z3(x, env, W)
    if isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool):
        return z3.BitVecVal(e.value, W)
    if isinstance(e, ast.Name):
        return env[e.id]
    if isinstance(e, ast.UnaryOp):
        x = go(e.operand)
        return ~x if isinstance(e.op, ast.Invert) else -x if isinstance(e.op, ast.USub) else z3.Not(x) if isinstance(e.op, ast.Not) else bad(e)
    if isinstance(e, ast.BoolOp):
        return (z3.And if isinstance(e.op, ast.And) else z3.Or)([go(x) for x in e.values])
    if isinstance(e, ast.BinOp) and type(e.op) in OPS:
        a, b = go(e.left), go(e.right)
        return {'+': lambda: a + b, '-': lambda: a - b, '*': lambda: a * b, '&': lambda: a & b, '|': lambda: a | b, '^': lambda: a ^ b, '<<': lambda: a << b,
                '>>': lambda: z3.LShR(a, b), '/': lambda: z3.UDiv(a, b), '%': lambda: z3.URem(a, b)}[OPS[type(e.op)]]()
    if isinstance(e, ast.Compare):
        xs, out = [go(x) for x in [e.left, *e.comparators]], []
        for op, a, b in zip(e.ops, xs, xs[1:]):
            if type(op) not in CMP:
                bad(e)
            out.append({'<': lambda: z3.ULT(a, b), '<=': lambda: z3.ULE(a, b), '>': lambda: z3.UGT(a, b), '>=': lambda: z3.UGE(a, b), '==': lambda: a == b,
                        '!=': lambda: a != b}[CMP[type(op)]]())
        return z3.And(out)
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and not e.keywords:
        a = [go(x) for x in e.args]
        if e.func.id == 'If' and len(a) == 3:
            return z3.If(a[0], a[1], a[2])
        if e.func.id in ('min', 'max') and len(a) == 2:
            return z3.If(z3.ULE(a[0], a[1]) == (e.func.id == 'min'), a[0], a[1])
    bad(e)


def to_c(e, T):
    go = lambda x: to_c(x, T)
    if isinstance(e, ast.Constant) and isinstance(e.value, int):
        return f'(({T}){e.value}u)' if e.value >= 0 else f'(({T})({e.value}))'
    if isinstance(e, ast.Name):
        return e.id if e.id == 'v' else 'p_' + e.id           # clear of the generated code's own names
    if isinstance(e, ast.UnaryOp):
        return f'(!{go(e.operand)})' if isinstance(e.op, ast.Not) else f'(({T})({"~" if isinstance(e.op, ast.Invert) else "-"}(uint64_t){go(e.operand)}))'
    if isinstance(e, ast.BoolOp):
        return '(' + (' && ' if isinstance(e.op, ast.And) else ' || ').join(map(go, e.values)) + ')'
    if isinstance(e, ast.BinOp):
        return f'(({T})((uint64_t){go(e.left)} {OPS[type(e.op)]} {go(e.right)}))'
    if isinstance(e, ast.Compare):
        xs = [e.left, *e.comparators]
        return '(' + ' && '.join(f'{go(a)} {CMP[type(op)]} {go(b)}' for op, a, b in zip(e.ops, xs, xs[1:])) + ')'
    a = [go(x) for x in e.args]
    return f'({a[0]} ? {a[1]} : {a[2]})' if e.func.id == 'If' else f'({a[0]} {"<" if e.func.id == "min" else ">"} {a[1]} ? {a[0]} : {a[1]})'


def guard(e):
    """(condition as an ast, the active branch) of If(c, x, v) or If(c, v, x); None for other shapes"""
    if isinstance(e, ast.Call) and getattr(e.func, 'id', '') == 'If' and len(e.args) == 3:
        c, a, b = e.args
        if isinstance(b, ast.Name) and b.id == 'v':
            return c, a
        if isinstance(a, ast.Name) and a.id == 'v':
            return ast.UnaryOp(ast.Not(), c), b
    return None


def facts(expr, lo, hi, W=16, params=None, where=None, timeout=60000):
    """{'end' | 'start' | 'up' | 'down': (True | False | None, counterexample)}: end: the guard, once false, stays false; start: once
    true, stays true; up, down: f is monotone over the values it changes (down
    is not asked, None, when up holds: either is enough)"""
    import z3
    from . import canary
    e = parse(expr)
    ps = sorted(names(e) - {'v'} | (names(parse(where)) - {'v'} if where else set()))
    v, w = z3.BitVec('v', W), z3.BitVec('w', W)
    P = {p: z3.BitVec(p, W) for p in ps}
    base = [z3.ULE(lo, v), z3.ULT(v, w), z3.ULE(w, hi)]
    for p, (a, b) in (params or {}).items():
        if p in P:
            base += [z3.ULE(a, P[p]), z3.ULE(P[p], b)]
    at = lambda x, y: to_z3(x, {**P, 'v': y}, W)
    if where:
        base.append(at(parse(where), v))
    # a shift by the width or more, or a division by 0, means different things to z3 and to C: keep them out
    for n in ast.walk(e):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.LShift, ast.RShift)):
            base += [z3.ULT(at(n.right, x), W) for x in (v, w)]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.FloorDiv, ast.Mod)):
            base += [at(n.right, x) != 0 for x in (v, w)]

    def ask(claim):
        s = canary.Solver()
        s.set('timeout', timeout)
        s.add(*base, z3.Not(claim))
        r = s.check()
        if r == z3.unsat:
            return True, None
        if r != z3.sat:
            return None, None
        m = s.model()
        return False, {n: m.eval(x, model_completion=True).as_long() for n, x in [('v', v), ('w', w), *P.items()]}
    out, g = {}, guard(e)
    fv, fw, on = at(e, v), at(e, w), z3.And(at(e, v) != v, at(e, w) != w)
    if g:
        cv, cw = at(g[0], v), at(g[0], w)
        out['end'], out['start'] = ask(z3.Implies(z3.Not(cv), z3.Not(cw))), ask(z3.Implies(cv, cw))
        on = z3.And(cv, cw)
    out['up'] = ask(z3.Implies(on, z3.ULE(fv, fw)))
    out['down'] = ask(z3.Implies(on, z3.UGE(fv, fw))) if out['up'][0] is not True else (None, None)
    return out


def generate(expr, got, W=16, name='step', sink_forgets=False):
    """(C text of NAME_plain and NAME, the rewrites used)"""
    e, T = parse(expr), f'uint{W}_t'
    ps = sorted(names(e) - {'v'})
    sig = ''.join(f', {T} p_{p}' for p in ps)
    g, used = guard(e), []
    pre, idx = '', 'size_t i = 0'
    c = to_c(g[0], T) if g else None
    if g and got['end'][0]:
        used.append('stop')
        pre = (f'    /* past the last v with {ast.unparse(g[0])} nothing changes: find it once */\n    size_t b = 0;\n'
               f'    for (size_t h = n; h > 0;) {{ size_t half = h / 2; {T} v = F[b + half]; if ({c}) {{ b += half + 1; h -= half + 1; }} else h = half; }}\n    n = b;\n')
    elif g and got['start'][0]:
        used.append('start')
        pre = (f'    /* before the first v with {ast.unparse(g[0])} nothing changes: find it once */\n    size_t b = 0;\n'
               f'    for (size_t h = n; h > 0;) {{ size_t half = h / 2; {T} v = F[b + half]; if (!{c}) {{ b += half + 1; h -= half + 1; }} else h = half; }}\n')
        idx = 'size_t i = b'
    body = to_c(g[1], T) if used else to_c(e, T)
    dedupe = sink_forgets and (got['up'][0] or got['down'][0])
    keep = 'w != v'
    decl = ''
    if dedupe:
        used.append('neighbours')
        decl, keep = '    uint32_t last = UINT32_MAX;                     /* equal results are neighbours: one is enough */\n' if W < 32 else \
            '    uint64_t last = UINT64_MAX;                     /* equal results are neighbours: one is enough */\n', '(w != v) & (w != last)'
    after = ' last = w != v ? w : last;' if dedupe else ''
    text = f'''/* Generated by santa waste rule from w = {ast.unparse(e)}. AI-assisted (Claude), human review required.
   F[0 .. n) must ascend. out has room for n results; returns how many. */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
size_t {name}_plain(const {T} *F, size_t n{sig}, {T} *out) {{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {{ {T} v = F[i], w = {to_c(e, T)}; out[k] = w; k += w != v; }}
    return k;
}}
size_t {name}(const {T} *F, size_t n{sig}, {T} *out) {{
#ifndef NDEBUG
    for (size_t i = 1; i < n; i++) assert(F[i - 1] <= F[i]);
#endif
{pre}{decl}    size_t k = 0;
    for ({idx}; i < n; i++) {{ {T} v = F[i], w = {body}; out[k] = w; k += {keep};{after} }}
    return k;
}}
'''
    return text, used


def check(text, expr, lo, hi, W, name, params, where, dedupe, bench=False, rounds=300, seed=1):
    """(lists compared, (ns before, after) or None, share of the results dropped): same results in the same order, equal neighbours counted once when dropped"""
    T, ps = f'uint{W}_t', sorted(names(parse(expr)) - {'v'})
    rng = {p: (params or {}).get(p, (0, (1 << W) - 1)) for p in ps}
    draw = ' '.join(f'{T} p_{p} = ({T})({a}u + r() % {b - a + 1}ull);' for p, (a, b) in rng.items())
    # a parameter used as a shift or a divisor stays where C defines it, as in the proof
    safe = ''.join(f' if ({to_c(x.right, T)} >= {W}) continue;' if isinstance(x.op, (ast.LShift, ast.RShift)) else f' if ({to_c(x.right, T)} == 0) continue;'
                   for x in ast.walk(parse(expr)) if isinstance(x, ast.BinOp) and isinstance(x.op, (ast.LShift, ast.RShift, ast.FloorDiv, ast.Mod)) and 'v' not in names(x.right))
    ok = f' {{ int fine = 1; for (size_t i = 0; i < n; i++) {{ {T} v = F[i]; fine &= !!{to_c(parse(where), T)}; }} if (!fine) continue; }}' if where else ''
    args = ''.join(f', p_{p}' for p in ps)
    N = min(hi - lo + 1, 10000)
    src = f'''{text}
#include <stdio.h>
#include <string.h>
#include <time.h>
#define santa_f0 {name}_plain
#define santa_f1 {name}
static uint64_t s_ = 88172645463325252ull; static uint64_t r(void) {{ s_ ^= s_ << 13; s_ ^= s_ >> 7; s_ ^= s_ << 17; return s_; }}
static double now(void) {{ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }}
static {T} F[{N} + 1], A[{N} + 1], B[{N} + 1];
static size_t uniq({T} *x, size_t n) {{ size_t k = 0; for (size_t i = 0; i < n; i++) if (!k || x[k - 1] != x[i]) x[k++] = x[i]; return k; }}
int main(void) {{ long tests = 0; double t0 = 0, t1 = 0, ra = 0, rb = 0;
    for (int q = 0; q < {rounds * 400} && tests < {rounds}; q++) {{ {draw}{safe} size_t n = 0; uint64_t span = {hi - lo + 1}ull, gap = 1 + (q % 4) * (span / {N} + 1);
        for (uint64_t v = {lo}ull; v <= {hi}ull && n < {N}; v += gap == 1 ? 1 : 1 + r() % (2 * gap)) F[n++] = ({T})v;{ok}
        size_t a = 0, b = 0; double b0 = 1e30, b1 = 1e30; for (int z = 0; z < {9 if bench else 1}; z++) {{ double t = now(); a = santa_f0(F, n{args}, A); t = now() - t; if (t < b0) b0 = t; t = now(); b = santa_f1(F, n{args}, B); t = now() - t; if (t < b1) b1 = t; }}
        t0 += b0; t1 += b1; ra += a; rb += b; if ({int(dedupe)}) {{ size_t b2 = uniq(B, b); if (b2 != b) {{ puts("DIFFERS: a repeat was kept"); return 1; }} a = uniq(A, a); }}
        if (a != b || memcmp(A, B, a * sizeof *A)) {{ printf("DIFFERS after %ld lists\\n", tests); return 1; }} tests++; }}
    printf("EQUAL %ld %.1f %.1f %.6f\\n", tests, t0 / (tests ? tests : 1), t1 / (tests ? tests : 1), ra ? 1 - rb / ra : 0); return 0; }}
'''
    with tempfile.TemporaryDirectory(prefix='santa_waste_') as d:
        c, x = os.path.join(d, 'c.c'), os.path.join(d, 'c')
        open(c, 'w').write(src)
        p = subprocess.run([os.environ.get('CC', 'cc'), '-O2', '-w', *(['-DNDEBUG'] if bench else []), '-o', x, c], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit('santa waste rule: the output does not compile: ' + p.stderr.strip()[:600])
        w = subprocess.run([x], capture_output=True, text=True).stdout.split()
    if w[:1] != ['EQUAL'] or int(w[1]) == 0:
        raise SystemExit('santa waste rule: the rewrite is wrong or no parameters were allowed: ' + (' '.join(w) or 'it crashed'))
    return int(w[1]), ((float(w[2]), float(w[3])) if bench else None), float(w[4])


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa waste rule', description=__doc__.split('\n\n')[0], epilog=__doc__.split('\n\n', 2)[2],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('expr')
    ap.add_argument('--lo', type=int, default=0)
    ap.add_argument('--hi', type=int)
    ap.add_argument('--width', type=int, default=16, choices=(8, 16, 32))
    ap.add_argument('--params', default='', help='ranges, k=LO:HI,m=LO:HI')
    ap.add_argument('--where', help='a condition on the parameters (and v) that always holds')
    ap.add_argument('--sink-forgets', action='store_true', help='what follows only marks or sets: equal results may be given once')
    ap.add_argument('--name', default='step')
    ap.add_argument('--emit', metavar='OUT.c')
    ap.add_argument('--bench', action='store_true')
    a = ap.parse_args(argv)
    hi = a.hi if a.hi is not None else (1 << a.width) - 1
    e = parse(a.expr)
    if 'v' not in names(e):
        ap.error('the expression must use v')
    if isinstance(e, (ast.Compare, ast.BoolOp)):
        ap.error("the expression is what the loop computes from v; a condition goes in If(...): 'If(v <= k, v*m, v)'")
    try:
        params = {k.strip(): tuple(map(int, r.split(':'))) for k, r in (x.split('=') for x in a.params.split(',') if x)}
    except ValueError:
        ap.error('--params k=LO:HI,m=LO:HI')
    if not re.fullmatch(r'[A-Za-z_]\w*', a.name) or not 0 <= a.lo <= hi < 1 << a.width:
        ap.error('--name must be a C identifier, and --lo <= --hi must fit the width')
    got = facts(a.expr, a.lo, hi, a.width, params, a.where)
    word = {'end': 'once the guard fails it fails for every larger v', 'start': 'once the guard holds it holds for every larger v',
            'up': 'the results never decrease where the guard holds', 'down': 'the results never increase where the guard holds'}
    if not guard(e):
        print('no guard: f is not If(c, x, v), so there is nothing to stop at')
    for k, (r, cex) in got.items():
        if (k == 'start' and got.get('end', (0,))[0]) or (k == 'down' and got['up'][0]):
            continue
        print(f'{word[k].replace(" where the guard holds", "") if not guard(e) else word[k]}: ' + ('proved (z3, every v and parameter in range)' if r else 'not decided (timeout)' if r is None else
              'refuted: ' + ', '.join(f'{n} = {x}' for n, x in cex.items())))
    text, used = generate(a.expr, got, a.width, a.name, a.sink_forgets)
    if not used:
        print('nothing to rewrite' + ('; equal results are neighbours: with --sink-forgets one of each run is enough' if got['up'][0] or got['down'][0] else ''))
        return 1
    tests, t, share = check(text, a.expr, a.lo, hi, a.width, a.name, params, a.where, 'neighbours' in used, a.bench)
    print('rewrite: ' + ' and '.join({'stop': 'stop at the end of the guard', 'start': 'start where the guard begins', 'neighbours': 'drop equal neighbours'}[u] for u in used) +
          f'; equal to the plain loop on {tests} lists with random parameters' +
          (f'; {share:.0%} of the results dropped as repeats' if 'neighbours' in used else ''))
    if t:
        print(f'bench: {t[0]:.0f} ns -> {t[1]:.0f} ns per list ({t[0] / t[1]:.1f}x), average over those lists')
    if a.emit:
        open(a.emit, 'w').write(text)
        print(f'wrote {a.emit}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
