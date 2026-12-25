"""santa explain: an argument a person can read and check, for an optimization SANTA found.

    python3 -m santa explain --before EXPR --after EXPR [--pre COND] [--width W] [--lean OUT.lean] [--md OUT.md]
    python3 -m santa explain --rule NAME                 a stored rule (santa/rules/rules.json)
    python3 -m santa explain GALLERY_ID [--md OUT.md]    a gallery entry, from its own fields
    python3 -m santa explain --controls                  the positive controls (each must give a non-empty answer)

Four questions, each answered with a verdict: proved, refuted (with a witness), or cannot tell (and why).
An explanation never fills a gap with prose.

  What changed?        the two programs, the changed lines marked
  Why equal?           a chain of named rewrites, each proved (by z3, at the width given, under the precondition);
                       when no chain is found within the limits: a one-bit truth table if both programs are
                       bitwise (the claim then holds lane by lane at every width), else SMT (said to be not
                       human-readable), else an exhaustive run at 8 bits for one or two inputs
  Why faster?          operation counts and the dependency depth of both programs (a model, labelled as such);
                       a gallery entry's own measurement and floor
  Why nothing shorter? santa synth's exhaustive search: every program shorter than the result, over the op set,
                       ruled out at 8 bits on every input the precondition admits (with whether the refutation
                       lifts to wider widths); or cannot tell

Expressions are Python syntax over unsigned bit-vectors: & | ^ ~ + - * << and >> (logical), constants, names;
preconditions also use ==, !=, <, <=, >, >= (unsigned), and, or. `--lean` writes the claim as a Lean theorem
over BitVec whose proof is the chain as a calc block, each step closed by bv_decide; the file is rejected
unless its statement mentions both programs, and only a build counts (`--check` runs Lean).
AI-assisted (Claude), human review required.
"""
import argparse
import ast
import difflib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import z3

from . import canary

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------ terms
# ('v', name) | ('c', value) | (op, a) for not/neg | (op, a, b) for and or xor add sub mul shl shr
BIN = {ast.BitAnd: 'and', ast.BitOr: 'or', ast.BitXor: 'xor', ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul',
       ast.LShift: 'shl', ast.RShift: 'shr'}
UN = {ast.Invert: 'not', ast.USub: 'neg'}
COMM = {'and', 'or', 'xor', 'add', 'mul'}
BITWISE = {'and', 'or', 'xor', 'not'}
PY = {'and': '&', 'or': '|', 'xor': '^', 'add': '+', 'sub': '-', 'mul': '*', 'shl': '<<', 'shr': '>>'}
PREC = {'or': 1, 'xor': 2, 'and': 3, 'shl': 4, 'shr': 4, 'add': 5, 'sub': 5, 'mul': 6}
LEAN = {'and': '&&&', 'or': '|||', 'xor': '^^^', 'add': '+', 'sub': '-', 'mul': '*', 'shl': '<<<', 'shr': '>>>'}


def parse(src):
    def go(n):
        if isinstance(n, ast.BinOp) and type(n.op) in BIN:
            return (BIN[type(n.op)], go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in UN:
            return (UN[type(n.op)], go(n.operand))
        if isinstance(n, ast.Name):
            return ('v', n.id)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return ('c', n.value)
        if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'LShR' and len(n.args) == 2:
            return ('shr', go(n.args[0]), go(n.args[1]))
        raise ValueError(f'not in the term language: {ast.dump(n)[:80]}')
    return go(ast.parse(src, mode='eval').body)


def show(t, outer=0):
    k = t[0]
    if k == 'v': return t[1]
    if k == 'c': return str(t[1]) if t[1] < 16 else hex(t[1])
    if k == 'not': return '~' + show(t[1], 9)
    if k == 'neg': return '-' + show(t[1], 9)
    p = PREC[k]
    r = str(t[2][1]) if k in ('shl', 'shr') and t[2][0] == 'c' else show(t[2], p + 1)
    s = f'{show(t[1], p)} {PY[k]} {r}'
    return f'({s})' if p < outer else s


def lean(t, W, outer=0):
    k = t[0]
    if k == 'v': return t[1]
    if k == 'c': return (hex(t[1]) if t[1] >= 16 else str(t[1])) + f'#{W}'
    if k == 'not': return '~~~' + lean(t[1], W, 9)
    if k == 'neg': return '-' + lean(t[1], W, 9)
    if k in ('shl', 'shr') and t[2][0] == 'c':
        s = f'{lean(t[1], W, 7)} {LEAN[k]} {t[2][1]}'
    else:
        p = PREC[k]
        s = f'{lean(t[1], W, p)} {LEAN[k]} {lean(t[2], W, p + 1)}'
    return f'({s})' if outer else s


def zterm(t, env, W):
    k = t[0]
    if k == 'v':
        if t[1] not in env:
            env[t[1]] = z3.BitVec(t[1], W)
        return env[t[1]]
    if k == 'c': return z3.BitVecVal(t[1], W)
    a = zterm(t[1], env, W)
    if k == 'not': return ~a
    if k == 'neg': return -a
    b = zterm(t[2], env, W)
    return {'and': lambda: a & b, 'or': lambda: a | b, 'xor': lambda: a ^ b, 'add': lambda: a + b,
            'sub': lambda: a - b, 'mul': lambda: a * b, 'shl': lambda: a << b, 'shr': lambda: z3.LShR(a, b)}[k]()


def zpre(src, env, W):
    """A precondition (Python syntax) over z3 bit-vectors; comparisons are unsigned."""
    if not src:
        return z3.BoolVal(True)
    def go(n):
        if isinstance(n, ast.BoolOp):
            parts = [go(v) for v in n.values]
            return z3.And(*parts) if isinstance(n.op, ast.And) else z3.Or(*parts)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return z3.Not(go(n.operand))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a = zterm(go_t(n.left), env, W); b = zterm(go_t(n.comparators[0]), env, W)
            op = type(n.ops[0])
            return {ast.Eq: lambda: a == b, ast.NotEq: lambda: a != b, ast.Lt: lambda: z3.ULT(a, b),
                    ast.LtE: lambda: z3.ULE(a, b), ast.Gt: lambda: z3.UGT(a, b), ast.GtE: lambda: z3.UGE(a, b)}[op]()
        if isinstance(n, ast.Call) and getattr(n.func, 'id', '') in ('ULT', 'ULE', 'UGT', 'UGE'):
            a, b = (zterm(go_t(x), env, W) for x in n.args)
            return getattr(z3, n.func.id)(a, b)
        raise ValueError(f'not a precondition: {ast.dump(n)[:80]}')
    def go_t(n):
        return parse(ast.unparse(n))
    return go(ast.parse(src, mode='eval').body)


def lean_pre(src, W):
    """The precondition as Lean hypotheses (a conjunction becomes several), or None if it cannot be written."""
    if not src:
        return []
    out = []
    def go(n):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            for v in n.values:
                go(v)
            return
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            sym = {ast.Eq: '=', ast.NotEq: '≠', ast.Lt: '<', ast.LtE: '≤', ast.Gt: '>', ast.GtE: '≥'}[type(n.ops[0])]
            a = lean(parse(ast.unparse(n.left)), W); b = lean(parse(ast.unparse(n.comparators[0])), W)
            out.append(f'{a} {sym} {b}')
            return
        if isinstance(n, ast.Call) and getattr(n.func, 'id', '') in ('ULT', 'ULE', 'UGT', 'UGE'):
            sym = {'ULT': '<', 'ULE': '≤', 'UGT': '>', 'UGE': '≥'}[n.func.id]
            a, b = (lean(parse(ast.unparse(x)), W) for x in n.args)
            out.append(f'{a} {sym} {b}')
            return
        raise ValueError('precondition not expressible as Lean hypotheses')
    go(ast.parse(src, mode='eval').body)
    return out


def ops_of(t):
    if t[0] in ('v', 'c'): return set()
    return {t[0]} | set().union(*(ops_of(c) for c in t[1:]))


def vars_of(t):
    if t[0] == 'v': return {t[1]}
    if t[0] == 'c': return set()
    return set().union(*(vars_of(c) for c in t[1:]))


def canon(t):
    """Operands of commutative operations sorted, so a match does not depend on operand order."""
    if t[0] in ('v', 'c'): return t
    kids = [canon(c) for c in t[1:]]
    if t[0] in COMM:
        kids.sort(key=repr)
    return (t[0], *kids)


def dag_cost(t):
    """(operations, depth) with shared subterms counted once: a model of the work, not a measurement."""
    seen = {}
    def go(x):
        if x[0] in ('v', 'c'): return 0
        if x in seen: return seen[x]
        d = 1 + max(go(c) for c in x[1:])
        seen[x] = d
        return d
    depth = go(canon(t))
    return len(seen), depth


# ------------------------------------------------------------------ rules
# name, vars (lower case: any term; upper case: a constant), lhs, rhs, precondition (Python syntax, may use the vars)
LIBRARY = [
    ('xor-self', 'x', 'x ^ x', '0', None), ('xor-zero', 'x', 'x ^ 0', 'x', None),
    ('and-self', 'x', 'x & x', 'x', None), ('or-self', 'x', 'x | x', 'x', None),
    ('and-zero', 'x', 'x & 0', '0', None), ('or-zero', 'x', 'x | 0', 'x', None),
    ('and-not-self', 'x', 'x & ~x', '0', None), ('not-not', 'x', '~~x', 'x', None),
    ('sub-self', 'x', 'x - x', '0', None), ('add-zero', 'x', 'x + 0', 'x', None),
    ('xor-assoc', 'x y z', '(x ^ y) ^ z', 'x ^ (y ^ z)', None),
    ('and-assoc', 'x y z', '(x & y) & z', 'x & (y & z)', None),
    ('or-assoc', 'x y z', '(x | y) | z', 'x | (y | z)', None),
    ('add-assoc', 'x y z', '(x + y) + z', 'x + (y + z)', None),
    ('absorb-and', 'x y', 'x & (x | y)', 'x', None), ('absorb-or', 'x y', 'x | (x & y)', 'x', None),
    ('de-morgan-and', 'x y', '~(x & y)', '~x | ~y', None), ('de-morgan-or', 'x y', '~(x | y)', '~x & ~y', None),
    ('and-or-distrib', 'x y z', 'x & (y | z)', '(x & y) | (x & z)', None),
    ('xor-as-or-disjoint', 'x y', 'x ^ y', 'x | y', '(x & y) == 0'),
    ('add-as-or-disjoint', 'x y', 'x + y', 'x | y', '(x & y) == 0'),
    ('add-as-xor-plus-carry', 'x y', 'x + y', '(x ^ y) + ((x & y) << 1)', None),
    ('add-self', 'x', 'x + x', 'x << 1', None),
    ('mul-2', 'x', 'x * 2', 'x << 1', None), ('mul-4', 'x', 'x * 4', 'x << 2', None),
    ('mul-8', 'x', 'x * 8', 'x << 3', None), ('mul-16', 'x', 'x * 16', 'x << 4', None),
    ('shl-add-self', 'x A', '(x << A) + (x << A)', 'x << (A + 1)', 'A < WIDTH - 1'),
    ('sub-as-add-not', 'x y', 'x - y', 'x + ~y + 1', None),
    ('neg-as-not', 'x', '-x', '~x + 1', None),
    ('shl-shl', 'x A B', '(x << A) << B', 'x << (A + B)', 'A + B < WIDTH and A < WIDTH and B < WIDTH'),
    ('shr-shr', 'x A B', '(x >> A) >> B', 'x >> (A + B)', 'A + B < WIDTH and A < WIDTH and B < WIDTH'),
    ('mask-under-mask', 'x A B', '(x & A) & B', 'x & (A & B)', None),
    ('xor-cancel', 'x y', '(x ^ y) ^ y', 'x', None),
    ('and-of-or-masked', 'p x h', '(p | x) & h', 'p & h', '(x & h) == 0'),
    ('and-not-disjoint', 'x y', 'x & ~y', 'x', '(x & y) == 0'),
]


class Rule:
    def __init__(self, name, vs, lhs, rhs, pre, source='SANTA explain library'):
        self.name, self.vars, self.pre, self.source = name, vs.split() if isinstance(vs, str) else list(vs), pre, source
        self.lhs, self.rhs = parse(lhs), parse(rhs)
        self.lhs_src, self.rhs_src = lhs, rhs
        self.reversible = vars_of(self.rhs) >= vars_of(self.lhs)

    def holds(self, W):
        env = {}
        L, R = zterm(self.lhs, env, W), zterm(self.rhs, env, W)
        P = zpre(self.pre.replace('WIDTH', str(W)) if self.pre else None, env, W)
        s = canary.Solver(); s.set('timeout', 20000)
        s.add(P, L != R)
        return s.check() == z3.unsat


def load_rules():
    rules = [Rule(*r) for r in LIBRARY]
    path = os.path.join(ROOT, 'santa', 'rules', 'rules.json')
    try:
        for r in json.load(open(path))['rules']:
            try:
                rules.append(Rule(r['name'], r['vars'], r['lhs'], r['rhs'], r.get('pre'), r.get('source', 'rules.json')))
            except (ValueError, SyntaxError):
                pass                                    # outside the term language (z3-only syntax)
    except OSError:
        pass
    return rules


def match(pat, t, vs, sub):
    k = pat[0]
    if k == 'v' and pat[1] in vs:
        if pat[1][0].isupper() and t[0] != 'c':
            return None
        if pat[1] in sub:
            return sub if sub[pat[1]] == t else None
        s2 = dict(sub); s2[pat[1]] = t
        return s2
    if k in ('v', 'c'):
        return sub if pat == t else None
    if t[0] != k or len(t) != len(pat):
        return None
    outs = []
    orders = [tuple(range(1, len(t)))]
    if k in COMM:
        orders.append((2, 1))
    for order in orders:
        s = sub
        for pi, ti in zip(range(1, len(pat)), order):
            s = match(pat[pi], t[ti], vs, s) if s is not None else None
        if s is not None:
            return s
    return None


def subst(pat, sub, W):
    k = pat[0]
    if k == 'v':
        return sub.get(pat[1], pat)
    if k == 'c':
        return pat
    kids = [subst(c, sub, W) for c in pat[1:]]
    if all(c[0] == 'c' for c in kids) and k in ('add',) and pat[1][0] == 'v' and pat[1][1][0].isupper():
        M = (1 << W) - 1
        return ('c', (kids[0][1] + kids[1][1]) & M)       # constant arithmetic in shl-shl / shr-shr
    if k == 'and' and all(c[0] == 'c' for c in kids):
        return ('c', kids[0][1] & kids[1][1])
    return (k, *kids)


def positions(t, path=()):
    yield path, t
    if t[0] not in ('v', 'c'):
        for i, c in enumerate(t[1:], 1):
            yield from positions(c, path + (i,))


def replace_at(t, path, new):
    if not path:
        return new
    i = path[0]
    return t[:i] + (replace_at(t[i], path[1:], new),) + t[i + 1:]


class Prover:
    """Proves rule preconditions at a site, under the global precondition, with z3 (cached)."""
    def __init__(self, W, pre_src, vars_):
        self.W, self.env = W, {}
        for v in vars_:
            self.env[v] = z3.BitVec(v, W)
        self.assume = zpre(pre_src, self.env, W)
        self.cache = {}

    def ok(self, rule, sub):
        if not rule.pre:
            return True
        key = (rule.name, tuple(sorted((k, v) for k, v in sub.items())))
        if key in self.cache:
            return self.cache[key]
        src = rule.pre.replace('WIDTH', str(self.W))
        env = dict(self.env)
        for name, t in sub.items():
            env[name] = zterm(t, self.env, self.W)
        s = z3.Solver(); s.set('timeout', 5000)
        s.add(self.assume, z3.Not(zpre(src, env, self.W)))
        r = s.check() == z3.unsat
        self.cache[key] = r
        return r


def steps_from(t, rules, prover):
    for path, sub in positions(t):
        for r in rules:
            for direction, a, b in (('', r.lhs, r.rhs), ('reversed', r.rhs, r.lhs)):
                if direction and not r.reversible:
                    continue
                s = match(a, sub, set(r.vars), {})
                if s is None:
                    continue
                if direction and any(v not in s for v in r.vars if v in vars_of(r.lhs)):
                    continue
                if not prover.ok(r, s):
                    continue
                new = subst(b, s, prover.W)
                yield replace_at(t, path, new), r, direction, path


def chain(before, after, rules, prover, depth=4, cap=40000, budget_s=30.0):
    """Meet-in-the-middle search for a rewrite chain, keyed by terms up to operand order (canon) but keeping
    the terms as rewritten. Returns [(term, rule, direction)] from before to after; rule None marks a step that
    only reorders operands of commutative operations."""
    t0 = time.time()
    A, B = canon(before), canon(after)
    if A == B:
        return [(before, None, ''), (after, None, '')] if before != after else [(before, None, '')]
    fa = {A: (before, None)}; fb = {B: (after, None)}
    la, lb = [before], [after]
    for d in range(depth):
        for front, seen, other, fwd in ((la, fa, fb, True), (lb, fb, fa, False)):
            nxt = []
            for t in front:
                for u, r, direction, _ in steps_from(t, rules, prover):
                    cu = canon(u)
                    if cu in seen:
                        continue
                    seen[cu] = (u, (canon(t), r, direction))
                    if cu in other:
                        return _path(fa, fb, cu)
                    nxt.append(u)
                    if len(seen) > cap or time.time() - t0 > budget_s:
                        return None
            front[:] = nxt
    return None


def _path(fa, fb, meet):
    left = []
    k = meet
    while fa[k][1] is not None:
        prev, r, d = fa[k][1]
        left.append((fa[k][0], r, d))
        k = prev
    left.reverse()
    out = [(fa[k][0], None, '')] + left
    k = meet
    if fb[k][0] != out[-1][0]:
        out.append((fb[k][0], None, ''))             # same term up to operand order
    while fb[k][1] is not None:
        prev, r, d = fb[k][1]
        out.append((fb[prev][0], r, 'reversed' if d == '' else ''))
        k = prev
    return out


# ------------------------------------------------------------------ fallbacks

def truth_table(before, after, pre_src):
    vs = sorted(vars_of(before) | vars_of(after))
    if len(vs) > 4 or not (ops_of(before) | ops_of(after)) <= BITWISE or pre_src:
        return None
    rows = []
    def ev1(t, a):
        k = t[0]
        if k == 'v': return a[t[1]]
        if k == 'c': return None
        x = ev1(t[1], a)
        if k == 'not': return 1 - x
        y = ev1(t[2], a)
        return {'and': x & y, 'or': x | y, 'xor': x ^ y}[k]
    if any(n[1][0] == 'c' for n in positions(before) for _ in [0] if n[1][0] == 'c') or \
            any(p[1][0] == 'c' for p in positions(after)) or any(p[1][0] == 'c' for p in positions(before)):
        return None
    ok = True
    for bits in itertools.product((0, 1), repeat=len(vs)):
        a = dict(zip(vs, bits))
        l, r = ev1(before, a), ev1(after, a)
        rows.append((bits, l, r))
        ok &= l == r
    return vs, rows, ok


def smt(before, after, pre_src, W, timeout_ms=30000):
    env = {}
    L, R = zterm(before, env, W), zterm(after, env, W)
    s = canary.Solver(); s.set('timeout', timeout_ms)
    s.add(zpre(pre_src, env, W), L != R)
    r = s.check()
    if r == z3.unsat:
        return 'proved', None
    if r == z3.sat:
        m = s.model()
        return 'refuted', {k: m.eval(v, model_completion=True).as_long() for k, v in env.items()}
    return 'unknown', None


SYNTH_OP = {'and': 'and', 'or': 'or', 'xor': 'xor', 'add': 'add', 'sub': 'sub', 'mul': 'mul', 'not': 'not'}


def synth_len(t):
    """Instructions in santa synth's op set (shifts by a constant: shli/shri), or None if outside it."""
    seen = set()
    def go(x):
        if x[0] in ('v', 'c'): return True
        if x in seen: return True
        k = x[0]
        if k in ('shl', 'shr'):
            if x[2][0] != 'c': return False
            seen.add(x); return go(x[1])
        if k not in SYNTH_OP: return False
        seen.add(x)
        return all(go(c) for c in x[1:])
    return len(seen) if go(canon(t)) else None


def nothing_shorter(before, after, pre_src, timeout_s=60, wide=32):
    """santa synth over all inputs at 8 bits: no program of length < len(after) at 8 bits or, when every op commutes with
    truncation, at any width. With a precondition only the 8-bit inputs that also meet it as `wide`-bit values count (a
    sum can wrap into the allowed range at 8 bits and not at 32), and the claim is for that width. (verdict, text)."""
    from . import synth
    k = synth_len(after)
    vs = sorted(vars_of(before) | vars_of(after))
    if k is None or not 1 <= len(vs) <= 2:
        return 'cannot tell', 'the result is outside santa synth\'s op set, or has more than two inputs'
    if k <= 1:
        return 'proved', 'the result is a single operation (or none): nothing is shorter'
    consts = [n[1][1] for t in (before, after) for n in positions(t) if n[1][0] == 'c'] + \
        [int(c, 0) for c in re.findall(r'\b(?:0x[0-9a-fA-F]+|\d+)\b', pre_src or '')]
    if any(c >= 256 for c in consts):
        return 'cannot tell', 'a constant does not fit in 8 bits, where the exhaustive search runs'
    W = 8
    env = {v: z3.BitVec(v, W) for v in vs}
    Pz = zpre(pre_src, env, W)
    wenv = {v: z3.BitVec(v, wide) for v in vs}
    Pw = zpre(pre_src, wenv, wide)
    def pre_ok(*x):
        if not pre_src:
            return True
        if not z3.is_true(z3.simplify(z3.substitute(Pw, *[(wenv[v], z3.BitVecVal(xi, wide)) for v, xi in zip(vs, x)]))):
            return False
        return z3.is_true(z3.simplify(z3.substitute(Pz, *[(env[v], z3.BitVecVal(xi, W)) for v, xi in zip(vs, x)])))
    dom = [x for x in itertools.product(range(256), repeat=len(vs)) if pre_ok(*x)]
    if not dom:
        return 'cannot tell', 'no 8-bit input satisfies the precondition'
    def f(*x):
        e = {}
        val = z3.simplify(z3.substitute(zterm(before, e, W), *[(e[v], z3.BitVecVal(xi, W)) for v, xi in zip(vs, x) if v in e]))
        return val.as_long()
    table = {x: f(*x) for x in dom}
    spec = {'inputs': len(vs), 'py': lambda *x: table[tuple(x)], 'domain': lambda: dom, 'names': vs}
    ops = sorted(set(SYNTH_OP[o] for o in ops_of(after) | ops_of(before) if o in SYNTH_OP) |
                 ({'shli', 'zero'} if 'shl' in ops_of(after) | ops_of(before) else set()) |
                 ({'shri'} if 'shr' in ops_of(after) | ops_of(before) else set()))
    logs = []
    t0 = time.time()
    prog, proofs = synth.cegis(spec, ops, W=W, min_len=1, max_len=k - 1, log=logs.append, timeout_ms=int(timeout_s * 1000))
    if prog is not None:
        if any(synth.run_prog(prog, x, W) != table[x] for x in dom):
            return 'cannot tell', 'santa synth returned a program that fails on the domain (a search error)'
        if any(i[0] == 'zero' for i in prog):
            return 'cannot tell', (f'8 bits cannot decide this: there a shift by 8 or more is just 0, so a program of {len(prog)} '
                                   'operation(s) with a longer shift may exist at wider widths')
        return 'cannot tell', ('at 8 bits a shorter program exists over {' + ', '.join(ops) + '}: ' +
                               '; '.join(synth.show(prog, len(vs), vs, W)) + '. It is not checked at wider widths.')
    if len(proofs) == k - 1:
        lifts = next((l for l in logs if 'refutations here hold' in l), '').strip()
        text = (f'every program of length 1..{k - 1} over {{{", ".join(ops)}}} was ruled out on all '
                f'{len(dom):,} inputs at 8 bits ({time.time() - t0:.1f} s) {lifts}')
        if pre_src:
            lifts = lifts and 'every wider width' in lifts
            return ('proved' if lifts else 'cannot tell'), text.replace('at every wider width', f'at {wide} bits, for inputs that meet the condition')
        return ('proved' if 'every wider width' in lifts else 'cannot tell'), text
    return 'cannot tell', f'santa synth gave up within {timeout_s:.0f} s per length'


# ------------------------------------------------------------------ the explanation

def explain_exprs(before_src, after_src, pre_src=None, W=32, depth=4, budget_s=30, short_s=60, rules=None):
    before, after = parse(before_src), parse(after_src)
    rules = rules if rules is not None else load_rules()
    prover = Prover(W, pre_src, vars_of(before) | vars_of(after))
    out = {'before': before, 'after': after, 'pre': pre_src, 'width': W}
    # why equal
    ch = chain(before, after, rules, prover, depth=depth, budget_s=budget_s)
    if ch:
        out['equal'] = ('proved', 'chain', ch)
    else:
        tt = truth_table(before, after, pre_src)
        if tt and tt[2]:
            out['equal'] = ('proved', 'table', tt)
        else:
            v, w = smt(before, after, pre_src, W)
            out['equal'] = ({'proved': 'proved', 'refuted': 'refuted', 'unknown': 'cannot tell'}[v], 'smt', w)
    # why faster
    out['cost'] = (dag_cost(before), dag_cost(after))
    # why nothing shorter
    out['shorter'] = nothing_shorter(before, after, pre_src, timeout_s=short_s, wide=W) if out['equal'][0] == 'proved' else \
        ('cannot tell', 'the programs are not proved equal')
    return out


def md_exprs(x):
    W, pre = x['width'], x['pre']
    L = [f'## `{show(x["before"])}`  →  `{show(x["after"])}`', '']
    L += ['**What changed?**', '', f'    before: {show(x["before"])}', f'    after:  {show(x["after"])}',
          f'    for every {W}-bit value of {", ".join(sorted(vars_of(x["before"]) | vars_of(x["after"])))}'
          + (f' with {pre}' if pre else ''), '']
    v, how, w = x['equal']
    L += [f'**Why equal?** {v}', '']
    if how == 'chain':
        for i, (t, r, d) in enumerate(w):
            if i == 0:
                L.append(f'      {show(t)}')
            elif r is None:
                L.append(f'    = {show(t)}    (operands of a commutative operation reordered)')
            else:
                why = f'by {r.name}' + (' (right to left)' if d == 'reversed' else '')
                if r.pre:
                    why += f', which needs {r.pre.replace("WIDTH", str(W))}: proved from ' + (pre or 'nothing') + ' by z3'
                L.append(f'    = {show(t)}    ({why})')
        L += ['', f'Each step is a rule of `{", ".join(sorted({r.source.split(" (")[0] for _, r, _ in w if r}))}`, '
              f'proved for all {W}-bit values (`santa explain --rule NAME` shows one).', '']
    elif how == 'table':
        vs, rows, _ = w
        L += ['Both programs use only bitwise operations, so each output bit depends only on the same bit of the '
              'inputs; the one-bit table below covers every case, and the claim holds lane by lane at every width.', '',
              '| ' + ' | '.join(vs) + ' | before | after |', '|' + '---|' * (len(vs) + 2)]
        L += ['| ' + ' | '.join(map(str, b)) + f' | {l} | {r} |' for b, l, r in rows]
        L.append('')
    else:
        if v == 'proved':
            L += [f'No rewrite chain within the search limits. z3 proves the two equal for all {W}-bit inputs'
                  + (f' with {pre}' if pre else '') + '. That proof is a solver run, not a human-readable argument.', '']
        elif v == 'refuted':
            L += ['They differ. Witness: ' + ', '.join(f'{k} = {hex(val)}' for k, val in sorted(w.items())), '']
        else:
            L += ['Cannot tell: no rewrite chain within the limits, and z3 timed out.', '']
    (bo, bd), (ao, ad) = x['cost']
    L += ['**Why faster?** ' + ('model' if (ao, ad) != (bo, bd) else 'cannot tell'), '',
          f'    operations (shared subterms once): {bo} -> {ao};  dependency depth: {bd} -> {ad}', '',
          'A count, not a measurement: whether it is faster on a machine is for santa bench / accept to say.', '']
    sv, st = x['shorter']
    L += [f'**Why nothing shorter?** {sv}', '', st, '']
    return '\n'.join(L)


def lean_exprs(x, name='santa_explain'):
    """A Lean file: the claim, proved by the calc chain (each step by bv_decide), or None if not a chain."""
    v, how, w = x['equal']
    if v != 'proved':
        return None
    W = x['width']
    vs = sorted(vars_of(x['before']) | vars_of(x['after']))
    hyps = lean_pre(x['pre'], W)
    binders = f'({" ".join(vs)} : BitVec {W})' + ''.join(f' (h{i} : {h})' for i, h in enumerate(hyps))
    terms = [t for t, _, _ in w] if how == 'chain' else [x['before']]
    if how == 'chain' and canon(terms[-1]) == canon(x['after']) and terms[-1] != x['after']:
        terms.append(x['after'])
    if terms[-1] != x['after']:
        terms.append(x['after'])
    lines = ['-- AI-assisted (Claude), human review required. Written by santa explain --lean.',
             'import Std.Tactic.BVDecide', '', f'theorem {name} {binders} :',
             f'    {lean(x["before"], W)} = {lean(x["after"], W)} := by', '  calc']
    first = True
    for a, b in zip(terms, terms[1:]):
        lhs = f'{lean(a, W)}' if first else '_'
        lines.append(f'    {lhs} = {lean(b, W)} := by bv_decide')
        first = False
    if len(terms) == 1:
        lines[-1] = '  bv_decide'
    src = '\n'.join(lines) + '\n'
    stmt = src.split(':= by', 1)[0]
    if lean(x['before'], W) not in stmt or lean(x['after'], W) not in stmt:
        raise ValueError('statement does not mention both programs: rejected')
    return src


def lean_check(path, timeout=600):
    """Build one file with the cloud/Mac toolchain (elan's lean). (ok, output)."""
    exe = shutil.which('lean') or os.path.expanduser('~/.elan/bin/lean')
    if not os.path.exists(exe):
        return None, 'no lean on PATH'
    try:
        p = subprocess.run([exe, path], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f'lean timed out after {timeout} s'
    return p.returncode == 0, (p.stdout + p.stderr).strip()


# ------------------------------------------------------------------ gallery entries

EQUAL_FROM_EVIDENCE = {'proved': 'proved', 'mechanized': 'proved', 'SAT-certified': 'proved',
                       'tested exhaustively': 'proved', 'by construction': 'proved',
                       'tested': 'cannot tell', 'sampled': 'cannot tell', 'measured': 'cannot tell'}
SHORTER_WORDS = re.compile(r'(nothing shorter|no shorter|none shorter|shortest|optimal|lower bound|floor|'
                           r'cannot be|no program|ruled out|minimal|fewest)', re.I)


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.;])\s+(?=[A-Z(])', text or '') if s.strip()]


def explain_entry(e):
    L = [f'## {e["id"]}: {e["title"]}', '']
    inp, out = e.get('input') or {}, e.get('output') or {}
    a, b = (inp.get('code') or '').splitlines(), (out.get('code') or '').splitlines()
    L += ['**What changed?**', '',
          f'From {inp.get("lang", "?")} ({len(a)} lines) to {out.get("lang", "?")} ({len(b)} lines).']
    if inp.get('lang') == out.get('lang') and a and b:
        diff = [l for l in difflib.unified_diff(a, b, 'before', 'after', lineterm='', n=1)][2:]
        if diff:
            L += ['', '```diff', *diff[:60], *(['...'] if len(diff) > 60 else []), '```']
    L.append('')
    ev = e.get('evidence', '')
    v = EQUAL_FROM_EVIDENCE.get(ev, 'cannot tell')
    cmds = [c for c in e.get('commands', []) if isinstance(c, dict)]
    L += [f'**Why equal?** {v} ({ev})', '']
    if v == 'proved':
        L.append(f'Evidence label "{ev}", from {", ".join(e.get("found_by") or []) or "the entry"}. '
                 'The checks that establish it, as the gallery reruns them:')
    else:
        L.append(f'The entry is labelled "{ev}": checked on the inputs its commands run, not proved for every '
                 'input. The commands:')
    L += [f'- `{c["cmd"]}` (expects: {c.get("expect", "")})' for c in cmds[:6]] or ['- (no commands recorded)']
    L.append('')
    m = e.get('metric') or {}
    L += ['**Why faster?** ' + ('measured' if m else 'cannot tell'), '']
    if m:
        ratio = (m['before'] / m['after']) if m.get('after') else None
        L.append(f'{m.get("name", "")}: {m.get("before")} -> {m.get("after")} {m.get("unit", "")}'
                 + (f' ({ratio:.2f}x)' if ratio and m.get('unit') not in ('%',) else '') + '.')
        if m.get('measured'):
            L.append(f'Measured: {m["measured"]}.')
    for key in ('gpu_floor', 'floor'):
        if e.get(key):
            f = e[key]
            L.append(f'Floor ({key}): ' + (json.dumps(f, ensure_ascii=False)[:300] if not isinstance(f, str) else f))
    L.append('')
    hits = [s for s in sentences(e.get('notes', '')) if SHORTER_WORDS.search(s)]
    if e.get('kind') in ('optimal', 'shorter') or hits:
        L += ['**Why nothing shorter?** ' + ('proved' if e.get('kind') == 'optimal' and v == 'proved' else 'see below'), '']
        L += [f'> {s}' for s in hits[:3]] or ['> (the entry is of kind "optimal" or "shorter"; its notes state the search)']
        L += ['', 'Quoted from the entry\'s notes; the verdict stands only with the entry\'s commands.']
    else:
        L += ['**Why nothing shorter?** cannot tell', '',
              'SANTA has no search or lower bound recorded for this entry.']
    L.append('')
    return '\n'.join(L)


# ------------------------------------------------------------------ controls

CONTROLS = [
    # (before, after, pre, width, what must happen)
    ('x & ~y', 'x', '(x & y) == 0', 32, 'chain'),
    ('(x ^ y) ^ y', 'x', None, 32, 'chain'),
    ('(p | x) & h', 'p & h', '(x & h) == 0', 32, 'chain'),
    ('(x << 3) << 2', 'x << 5', None, 32, 'chain'),
    ('~(x & y) ^ (~x | ~y)', '0', None, 32, 'chain'),
    ('(a & b) | (~a & c)', '((b ^ c) & a) ^ c', None, 32, 'table'),
    ('x + y', 'x | y', None, 32, 'refuted'),
    ('x + x', 'x << 1', None, 16, 'shorter-proved'),
]


def run_controls(log=print):
    bad = 0
    for before, after, pre, W, want in CONTROLS:
        x = explain_exprs(before, after, pre, W, short_s=60)
        v, how, _ = x['equal']
        ok = {'chain': v == 'proved' and how == 'chain' and len(x['equal'][2]) > 1,
              'table': v == 'proved' and how in ('table', 'chain'),
              'refuted': v == 'refuted',
              'shorter-proved': x['shorter'][0] == 'proved'}[want]
        bad += not ok
        log(f'{"ok  " if ok else "FAIL"} {before} -> {after}{" given " + pre if pre else ""}: equal {v} by {how}; '
            f'shorter {x["shorter"][0]} (want {want})')
    log(f'controls: {len(CONTROLS) - bad} of {len(CONTROLS)} as required')
    return bad == 0


def main(argv):
    ap = argparse.ArgumentParser(prog='santa explain')
    ap.add_argument('entry', nargs='?')
    ap.add_argument('--before'); ap.add_argument('--after'); ap.add_argument('--pre')
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--rule')
    ap.add_argument('--controls', action='store_true')
    ap.add_argument('--md'); ap.add_argument('--lean'); ap.add_argument('--check', action='store_true')
    ap.add_argument('--depth', type=int, default=4); ap.add_argument('--budget', type=float, default=30)
    ap.add_argument('--all-gallery', metavar='DIR', help='write one Markdown file per gallery entry into DIR')
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    if a.controls:
        return 0 if run_controls() else 1
    if a.all_gallery:
        sys.path.insert(0, ROOT)
        from . import gallery
        os.makedirs(a.all_gallery, exist_ok=True)
        n = 0
        for e in gallery.load():
            open(os.path.join(a.all_gallery, e['id'] + '.md'), 'w').write(explain_entry(e)); n += 1
        print(f'santa explain: {n} gallery explanations written to {a.all_gallery}')
        return 0
    if a.entry:
        from . import gallery
        e = next((x for x in gallery.load() if x['id'] == a.entry), None)
        if e is None:
            print(f'santa explain: no gallery entry {a.entry}'); return 2
        text = explain_entry(e)
    else:
        if a.rule:
            r = next((r for r in load_rules() if r.name == a.rule), None)
            if r is None:
                print(f'santa explain: no rule {a.rule}'); return 2
            a.before, a.after, a.pre = r.lhs_src, r.rhs_src, (r.pre or '').replace('WIDTH', str(a.width)) or None
        if not (a.before and a.after):
            ap.error('give GALLERY_ID, --rule NAME, or --before and --after')
        x = explain_exprs(a.before, a.after, a.pre, a.width, a.depth, a.budget)
        text = md_exprs(x)
        if a.lean:
            src = lean_exprs(x)
            if src is None:
                print('santa explain: no Lean output (the programs are not proved equal)')
            else:
                open(a.lean, 'w').write(src)
                if a.check:
                    ok, msg = lean_check(a.lean)
                    text += f'\n**Lean**: `{a.lean}` ' + ({True: 'builds (mechanized).', False: 'does NOT build:\n\n' + msg,
                                                          None: 'not built (' + str(msg) + ').'}[ok]) + '\n'
    if a.md:
        open(a.md, 'w').write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
