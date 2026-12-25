"""santa loop invariants: known-bits and interval fixed points for a loop, with a certificate (proposal P5.1).

    santa tnum loop FILE [--cert DIR]      # known bits
    santa swar loop FILE [--cert DIR]      # known bits and intervals (lanes stay in range)

A loop file, w-bit unsigned variables, the body run any number of times (the exit test is not modelled, so the
invariant holds on every iteration of every exit):

    width 16
    init x = 0x0010          # a constant, lo..hi, or a bit pattern like 0b0001xxxx (x: unknown)
    init n = 0..9
    body
      x = ((x << 1) | (x >> 3)) & 0x00f0
      n = (n + 1) & 7

Kleene iteration from the entry state, I <- I join F(I):
* known bits (the tnum transfer functions of santa/tnum.py, sound at every width by `santa tnum prove`): each step
  only loses known bits, so it stops within w steps a variable, no widening needed;
* intervals (unsigned; wrap goes to the full range): widened, when a bound grows, to the next threshold among the
  program's own masks and constants (2^k - 1 and c, as the proposal says), then to the full range.
The invariant is both together. Certificate: one bit-vector query, init in I and F(I) in I (z3: unsat). With --cert
it goes through santa/cert_sat.py: an LRAT certificate checked by Lean's kernel, and, when the variables have at most
16 bits in all, the claim itself over Lean BitVec checked on every input (mechanized). By Kleene's argument
(zoo ct-asap-fixpoint) I then holds on every iteration. AI-assisted (Claude), human review required.
"""
import argparse
import ast
import re
import sys

from .tnum import Tnum


# ---------------------------------------------------------------- the loop language

def parse(text):
    prog = {'w': 64, 'init': {}, 'body': []}
    mode = None
    for raw in text.splitlines():
        line = raw.split('#')[0].strip()
        if not line:
            continue
        if line.startswith('width '):
            prog['w'] = int(line.split()[1])
        elif line.startswith('init '):
            m = re.match(r'init\s+(\w+)\s*=\s*(.+)$', line)
            if not m:
                raise ValueError(f'bad init line: {raw}')
            prog['init'][m.group(1)] = m.group(2).strip()
        elif line == 'body':
            mode = 'body'
        elif mode == 'body':
            m = re.match(r'(\w+)\s*=\s*(.+)$', line)
            if not m:
                raise ValueError(f'bad body line: {raw}')
            prog['body'].append((m.group(1), ast.parse(m.group(2), mode='eval').body))
        else:
            raise ValueError(f'unexpected line: {raw}')
    for v, _ in prog['body']:
        prog['init'].setdefault(v, '0..' + str((1 << prog['w']) - 1))
    return prog


def init_values(spec, w):
    """(Tnum, (lo, hi)) of an init spec"""
    spec = spec.replace('_', '')
    if '..' in spec:
        lo, hi = (int(x, 0) for x in spec.split('..'))
        return Tnum.from_range(lo, hi, w), (lo, hi)
    if spec.startswith('0b') and 'x' in spec:
        bits = spec[2:]
        v = int(bits.replace('x', '0'), 2)
        m = int(''.join('1' if c == 'x' else '0' for c in bits), 2)
        return Tnum(v, m, w), (v, v | m)
    c = int(spec, 0)
    return Tnum.const(c, w), (c, c)


def constants(prog):
    """the program's constants and masks: interval widening thresholds"""
    out = set()
    for _, e in prog['body']:
        for n in ast.walk(e):
            if isinstance(n, ast.Constant) and isinstance(n.value, int):
                out.add(n.value)
                out.add((1 << n.value.bit_length()) - 1)
    return out


# ---------------------------------------------------------------- the two domains

class Itv:
    """an unsigned interval [lo, hi] at width w"""
    __slots__ = ('lo', 'hi', 'w')

    def __init__(self, lo, hi, w):
        top = (1 << w) - 1
        if lo < 0 or hi > top or lo > hi:
            lo, hi = 0, top
        self.lo, self.hi, self.w = lo, hi, w

    def __eq__(self, o):
        return (self.lo, self.hi) == (o.lo, o.hi)

    def __repr__(self):
        return f'[{self.lo:#x}, {self.hi:#x}]'


def eval_abs(e, env, w):
    """(Tnum, Itv) of an expression over the abstract environment"""
    top = (1 << w) - 1
    if isinstance(e, ast.Constant):
        return Tnum.const(e.value & top, w), Itv(e.value & top, e.value & top, w)
    if isinstance(e, ast.Name):
        return env[e.id]
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Invert):
        t, i = eval_abs(e.operand, env, w)
        return ~t, Itv(top - i.hi, top - i.lo, w)
    if isinstance(e, ast.BinOp):
        (ta, ia), (tb, ib) = eval_abs(e.left, env, w), eval_abs(e.right, env, w)
        op = type(e.op)
        if op is ast.Add:
            return ta + tb, Itv(ia.lo + ib.lo, ia.hi + ib.hi, w)
        if op is ast.Sub:
            return ta - tb, Itv(ia.lo - ib.hi, ia.hi - ib.lo, w)
        if op is ast.BitAnd:
            return ta & tb, Itv(0, min(ia.hi, ib.hi), w)
        if op is ast.BitOr:
            return ta | tb, Itv(max(ia.lo, ib.lo), min(top, (1 << max(ia.hi, ib.hi).bit_length()) - 1), w)
        if op is ast.BitXor:
            return ta ^ tb, Itv(0, min(top, (1 << max(ia.hi, ib.hi).bit_length()) - 1), w)
        if op in (ast.LShift, ast.RShift):
            if ib.lo != ib.hi:
                raise ValueError('shift by a varying amount: write a constant')
            k = ib.lo
            if op is ast.LShift:
                return ta << k, Itv(ia.lo << k, ia.hi << k, w)
            return ta >> k, Itv(ia.lo >> k, ia.hi >> k, w)
        if op is ast.Mult and ib.lo == ib.hi:
            k = ib.lo
            return ta * Tnum.const(k, w), Itv(ia.lo * k, ia.hi * k, w)
    raise ValueError(f'unsupported: {ast.unparse(e)}')


def step(prog, env):
    """one run of the body on the abstract environment (statements in order)"""
    env = dict(env)
    for v, e in prog['body']:
        env[v] = eval_abs(e, env, prog['w'])
    return env


def widen(old, new, thresholds, w):
    """interval widening: a bound that moved jumps to the next threshold, then to the end of the range"""
    top = (1 << w) - 1
    lo = old.lo if new.lo >= old.lo else max([t for t in thresholds if t <= new.lo] + [0])
    hi = old.hi if new.hi <= old.hi else min([t for t in thresholds if t >= new.hi] + [top])
    return Itv(lo, hi, w)


def fixpoint(prog, max_rounds=None):
    """(invariant {var: (Tnum, Itv)}, rounds)"""
    w = prog['w']
    env = {v: init_values(s, w) for v, s in prog['init'].items()}
    env = {v: (t, Itv(lo, hi, w)) for v, (t, (lo, hi)) in env.items()}
    th = sorted(constants(prog) | {0, (1 << w) - 1})
    limit = max_rounds or (w * len(env) * 2 + 4)
    for r in range(1, limit + 1):
        nxt = step(prog, env)
        new = {}
        for v, (t, i) in env.items():
            tn, iv = nxt[v]
            new[v] = (t.join(tn), widen(i, Itv(min(i.lo, iv.lo), max(i.hi, iv.hi), w), th, w))
        if all(new[v][0] == env[v][0] and new[v][1] == env[v][1] for v in env):
            return env, r
        env = new
    raise RuntimeError(f'no fixed point within {limit} rounds')


# ---------------------------------------------------------------- the certificate: one bit-vector query

def concrete(e, env, w):
    import z3
    if isinstance(e, ast.Constant):
        return z3.BitVecVal(e.value, w)
    if isinstance(e, ast.Name):
        return env[e.id]
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Invert):
        return ~concrete(e.operand, env, w)
    a, b = concrete(e.left, env, w), concrete(e.right, env, w)
    op = type(e.op)
    return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.BitAnd: lambda: a & b, ast.BitOr: lambda: a | b,
            ast.BitXor: lambda: a ^ b, ast.LShift: lambda: a << b, ast.RShift: lambda: z3.LShR(a, b),
            ast.Mult: lambda: a * b}[op]()


def member(x, t, i):
    import z3
    return z3.And(x & ~z3.BitVecVal(t.m, t.w) == t.v, z3.UGE(x, i.lo), z3.ULE(x, i.hi))


def queries(prog, inv):
    """[(name, claim, assertions)] whose unsatisfiability is the certificate: init in I, and F(I) in I"""
    import z3
    w = prog['w']
    out = []
    xs = {v: z3.BitVec(v, w) for v in inv}
    init = []
    for v, s in prog['init'].items():
        t, (lo, hi) = init_values(s, w)
        init.append(z3.And(xs[v] & ~z3.BitVecVal(t.m, w) == t.v, z3.UGE(xs[v], lo), z3.ULE(xs[v], hi)))
    out.append(('init', 'every entry state is in the invariant',
                init + [z3.Not(z3.And([member(xs[v], *inv[v]) for v in inv]))]))
    env = dict(xs)
    for v, e in prog['body']:
        env[v] = concrete(e, env, w)
    out.append(('step', 'one run of the body from the invariant stays in it',
                [member(xs[v], *inv[v]) for v in inv] + [z3.Not(z3.And([member(env[v], *inv[v]) for v in inv]))]))
    return out


def certify(prog, inv, outdir=None, name='loop', check=True):
    """z3 verdicts, and with outdir P1 certificates; [(query, verdict line)]"""
    import z3
    lines = []
    for qn, claim, asserts in queries(prog, inv):
        s = z3.Solver()
        s.add(*asserts)
        r = s.check()
        if r != z3.unsat:
            lines.append((qn, f'NOT inductive: z3 says {r}' + (f' at {s.model()}' if r == z3.sat else '')))
            continue
        if outdir:
            from . import cert_sat
            lines.append((qn, 'proved (SMT); ' + cert_sat.certify_and_check(
                asserts, f'{name}_{qn}', f'{name}: {claim}', outdir, check)))
        else:
            lines.append((qn, 'proved (SMT)'))
    return lines


def show(prog, inv):
    out = []
    for v, (t, i) in inv.items():
        out.append(f'  {v}: known bits {t!r}, interval {i!r}')
    return out


def main(argv=None, prog_name='santa tnum loop'):
    ap = argparse.ArgumentParser(prog=prog_name, description=__doc__.split('\n\n')[0])
    ap.add_argument('file')
    ap.add_argument('--cert', metavar='DIR', help='write P1 certificates of init and step to DIR and check them')
    a = ap.parse_args(argv)
    prog = parse(open(a.file).read())
    inv, rounds = fixpoint(prog)
    print(f'{a.file}: fixed point after {rounds} round(s); invariant:')
    print('\n'.join(show(prog, inv)))
    name = re.sub(r'\W', '_', a.file.rsplit('/', 1)[-1].rsplit('.', 1)[0])
    bad = 0
    for qn, line in certify(prog, inv, a.cert, name):
        print(f'  {qn}: {line}')
        bad += 'NOT' in line or 'REJECTED' in line
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
