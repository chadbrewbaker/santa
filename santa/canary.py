"""santa canary: settle a solver question with a few evaluations, before (or instead of) the full solver call.
AI-assisted (Claude), human review required.

    python3 -m santa canary FILE.smt2 ...          each file: the answer, how it was found, and how long z3 alone takes
    python3 -m santa canary --lhs 'x*100 + y*100' --rhs '(x + y)*25 << 2' [--width 32]

    from santa import canary;  s = canary.Solver()  a z3.Solver whose check() tries the steps below in this order

1. z3 for 15 ms. Most questions SANTA asks end here, faster than Python could write them down again.
2. Canaries that say NO. Corner values, inputs that settled earlier questions, neighbours of the constants in the formula and random
   values, all at once with numpy. An input that satisfies every assertion is the answer; z3 confirms it with the values filled in.
3. Input sets that say YES. Suppose the difference of the two sides is a sum of pieces and each piece reads only a few digits
   of the input (a digit: one bit, or a small variable with its own condition). Then the sides are equal for ALL inputs exactly when they are
   equal on the inputs whose digits are 0 outside one piece's digits. Proof: write f(x) as the sum over digit sets U of
   f_U(x) = sum over V in U of (-1)^(|U|-|V|) f(x with the digits outside V set to 0). A piece that reads only S adds nothing to f_U unless
   U is inside S, and then f_U is made of tested inputs, which are all 0. This needs only that + is a commutative group, so it holds mod 2^w,
   and again with xor for +.
   100*a + 100*d in 32 bits: each piece reads one bit, 61 inputs decide. (x + y)*(x - y) = x*x - y*y in 64 bits: two bits, about 12,000.
   Where a piece would read too much, its operand becomes a fresh variable: what is true for every value of it is true for the real one
   (a difference found that way says nothing).
4. z3 with the caller's own limit. Steps 2 and 3 get half a second, then z3 two, then 2 and 3 ten more, then z3 the rest.

What a yes rests on: the pieces are found by this file, which is tested (tests/test_canary.py: random formulas against z3, and a planted
mistake that has to show) but not proved. A claim that needs a certificate still goes through z3 and santa/cert_sat.py.

The pieces come from the shape of the formula: + - * by anything, shifts and masks (a sum splits at a bit no carry can cross), and, or, xor,
not, concat, extract, if-then-else, loads. A condition that is an `and` of small ones (every byte is a digit) splits the question into
cases. Floating point and quantifiers go straight to 4.
"""
import argparse
import collections
import sys
import time

import numpy as np
import z3

FIRST = 15               # ms for z3 in step 1
TERMS = 60_000           # pieces a value may have
POINTS = 1 << 21         # inputs an input set may have
READ = 16                # digits one piece may read
SHARES = (.5, 2000), (10, None)      # seconds for steps 2 and 3, then ms for step 4; again with more when the first turn ran out of time
SMALL = 12               # a variable of up to this many bits is one digit when a condition reads it alone
ALL = 1 << 23            # inputs times operations, to try every input
CHUNK = 1 << 15


BY = [float('inf')]      # when steps 2 and 3 have to be done


def hurry():
    if time.perf_counter() > BY[0]:
        raise No('out of time')


class No(Exception):
    """the question is outside what this step can do"""


# ---------------------------------------------------------------- the formula as a list, and its value on many inputs at once

K = z3.z3consts if hasattr(z3, 'z3consts') else z3
OPS = {z3.Z3_OP_BADD: 'add', z3.Z3_OP_BSUB: 'sub', z3.Z3_OP_BMUL: 'mul', z3.Z3_OP_BNEG: 'neg', z3.Z3_OP_BAND: 'and', z3.Z3_OP_BOR: 'or',
       z3.Z3_OP_BXOR: 'xor', z3.Z3_OP_BNOT: 'not', z3.Z3_OP_BNAND: 'nand', z3.Z3_OP_BNOR: 'nor', z3.Z3_OP_BXNOR: 'xnor',
       z3.Z3_OP_BSHL: 'shl', z3.Z3_OP_BLSHR: 'lshr', z3.Z3_OP_BASHR: 'ashr', z3.Z3_OP_CONCAT: 'concat', z3.Z3_OP_EXTRACT: 'extract',
       z3.Z3_OP_ZERO_EXT: 'zext', z3.Z3_OP_SIGN_EXT: 'sext', z3.Z3_OP_ROTATE_LEFT: 'rol', z3.Z3_OP_ROTATE_RIGHT: 'ror',
       z3.Z3_OP_EXT_ROTATE_LEFT: 'rolv', z3.Z3_OP_EXT_ROTATE_RIGHT: 'rorv', z3.Z3_OP_REPEAT: 'repeat',
       z3.Z3_OP_BUDIV: 'udiv', z3.Z3_OP_BUREM: 'urem', z3.Z3_OP_BUDIV_I: 'udiv', z3.Z3_OP_BUREM_I: 'urem',
       z3.Z3_OP_BSDIV: 'sdiv', z3.Z3_OP_BSREM: 'srem', z3.Z3_OP_BSDIV_I: 'sdiv', z3.Z3_OP_BSREM_I: 'srem',
       z3.Z3_OP_ULEQ: 'ule', z3.Z3_OP_ULT: 'ult', z3.Z3_OP_UGEQ: 'uge', z3.Z3_OP_UGT: 'ugt',
       z3.Z3_OP_SLEQ: 'sle', z3.Z3_OP_SLT: 'slt', z3.Z3_OP_SGEQ: 'sge', z3.Z3_OP_SGT: 'sgt',
       z3.Z3_OP_EQ: 'eq', z3.Z3_OP_DISTINCT: 'ne', z3.Z3_OP_NOT: 'bnot', z3.Z3_OP_AND: 'band', z3.Z3_OP_OR: 'bor', z3.Z3_OP_XOR: 'bxor',
       z3.Z3_OP_IMPLIES: 'imp', z3.Z3_OP_IFF: 'eq', z3.Z3_OP_ITE: 'ite'}
FOLD = {'add', 'mul', 'and', 'or', 'xor', 'band', 'bor', 'bxor', 'concat'}


class Node:
    __slots__ = ('op', 'a', 'p', 'w')         # operation, operands (numbers of earlier nodes), parameter, width (0: true or false)

    def __init__(self, op, a=(), p=None, w=0):
        self.op, self.a, self.p, self.w = op, a, p, w


class Formula:
    """z3 terms as one list of nodes, each once"""

    def __init__(self, exprs, limit=20_000):
        self.nodes, self.vars, at, self.memo = [], {}, {}, {}
        self.roots, self.const, self.loose, self.stores = [], set(), False, {}
        for root in exprs:
            todo = [root]
            while todo:
                e = todo[-1]
                i = e.get_id()
                if i in at:
                    todo.pop()
                    continue
                if not z3.is_app(e):
                    raise No('a quantifier')
                if e.decl().kind() == z3.Z3_OP_SELECT:
                    base, more, ids = self.memory(e.arg(0))
                    kids, ids = [e.arg(1)] + more, [e.arg(1).get_id()] + ids
                else:
                    base, kids = None, e.children()
                    ids = [k.get_id() for k in kids]
                wait = [k for k, x in zip(kids, ids) if x not in at]
                if wait:
                    todo += wait
                    continue
                todo.pop()
                a = [at[x] for x in ids]
                at[i] = self.one(e, a) if base is None else self.load(e, base, a, e.size())
                if len(self.nodes) > limit:
                    raise No('a large formula')
            self.roots.append(at[root.get_id()])
        self.keep = exprs                     # the ids above are good only while the terms live

    def add(self, op, a=(), p=None, w=0):
        key = (op, tuple(a), p, w)
        if key not in self.memo:
            self.memo[key] = len(self.nodes)
            self.nodes.append(Node(op, tuple(a), p, w))
        return self.memo[key]

    def one(self, e, a):
        k, w = e.decl().kind(), e.size() if z3.is_bv(e) else 0
        if z3.is_bv_value(e):
            v = e.as_long()
            self.const.add((w, v))
            return self.add('const', (), v, w)
        if k in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE):
            return self.add('const', (), int(k == z3.Z3_OP_TRUE), 0)
        if not (z3.is_bv(e) or z3.is_bool(e)):
            raise No(f'a {e.sort()}')
        if k == z3.Z3_OP_UNINTERPRETED and not a:
            n = self.add('var', (), e.decl().name(), w)
            self.vars[n] = e
            return n
        op = OPS.get(k)
        if op is None or (op == 'ne' and len(a) != 2):
            raise No(f'the operation {e.decl().name()}')
        if op in FOLD and len(a) == 1:
            return a[0]
        if op in ('band', 'bor') and not a:
            return self.add('const', (), int(op == 'band'), 0)
        if op in FOLD and len(a) > 2:
            r = a[0]
            for x in a[1:]:
                r = self.add(op, (r, x), None, self.nodes[r].w + self.nodes[x].w if op == 'concat' else w)
            return r
        if op in ('nand', 'nor', 'xnor'):
            return self.add('not', (self.add({'nand': 'and', 'nor': 'or', 'xnor': 'xor'}[op], a, None, w),), None, w)
        if op == 'repeat':
            r = a[0]
            for _ in range(w // self.nodes[a[0]].w - 1):
                r = self.add('concat', (r, a[0]), None, self.nodes[r].w + self.nodes[a[0]].w)
            return r
        return self.add(op, a, tuple(e.decl().params()) or None, w)

    def memory(self, m):
        """what was there at first, and address and value of every store, the last one first, with their ids"""
        i = m.get_id()
        if i not in self.stores:
            out = []
            while m.decl().kind() == z3.Z3_OP_STORE:
                out += [m.arg(1), m.arg(2)]
                m = m.arg(0)
            if m.decl().kind() == z3.Z3_OP_CONST_ARRAY:
                out.append(m.arg(0))
            elif m.decl().kind() != z3.Z3_OP_UNINTERPRETED or m.num_args():
                raise No('memory of another shape')
            self.stores[i] = m, out, [x.get_id() for x in out]
        return self.stores[i]

    def load(self, e, m, a, w):
        """a load: the last store to that address, else what the memory held at first, a variable of its own"""
        at = a[0]
        pairs = list(zip(a[1::2], a[2::2]))
        known = self.nodes[at].op == 'const'
        hit = next((k for k, (b, _) in enumerate(pairs) if b == at), None)
        if hit is not None:                                                # nothing before the last store to this very address matters
            r, pairs = pairs[hit][1], pairs[:hit]
        elif m.decl().kind() == z3.Z3_OP_CONST_ARRAY:
            r = a[-1]
        else:
            r = self.add('var', (), f'{m}[{self.nodes[at].p if known else f"node {at}"}]', w)
            self.vars[r] = z3.Select(m, e.arg(1))
            self.loose |= not known                                         # two addresses may be one: good for "never", not for an input
        for b, v in reversed(pairs):
            if known and self.nodes[b].op == 'const':
                r = v if self.nodes[b].p == self.nodes[at].p else r
            else:
                r = self.add('ite', (self.add('eq', (at, b)), v, r), None, w)
        return r

    def run(self, env, upto=None, cut=None):
        """the value of every root (or of the nodes in upto) for arrays of inputs {node of the variable: values}"""
        val, want = {}, list(self.roots if upto is None else upto)
        need, todo = set(), list(want)
        while todo:
            i = todo.pop()
            if i not in need:
                need.add(i)
                if i not in env:
                    todo += self.nodes[i].a
        n = len(next(iter(env.values()))) if env else 1
        for i in sorted(need):
            val[i] = env[i] if i in env else value(self.nodes[i], [val[j] for j in self.nodes[i].a], [self.nodes[j].w for j in self.nodes[i].a], n)
        return [val[i] for i in want]


def value(d, a, wa, n):
    """one operation on arrays: uint64 up to 64 bits, Python integers above, bool for true or false"""
    op, w = d.op, d.w
    big = w > 64 or any(x > 64 for x in wa)
    if op == 'var':
        raise No('a variable without a value')
    if op == 'const':
        return np.full(n, bool(d.p)) if w == 0 else np.full(n, d.p, dtype=object if w > 64 else np.uint64)
    if big:
        a = [x if x.dtype == object or x.dtype == bool else x.astype(object) for x in a]
    M = (1 << w) - 1
    T = (lambda v: v) if big else np.uint64
    if big:
        cut = lambda r: (r & M) if w > 64 else (r & M).astype(np.uint64)
    else:
        cut = (lambda r: r) if w == 64 else (lambda r: r & np.uint64(M))
    signed = lambda x, k: x ^ T(1 << (k - 1))                              # keeps the order
    pick = lambda c, x, y: np.where(c, x, y)
    if op == 'add':
        return cut(a[0] + a[1])
    if op == 'sub':
        return cut(a[0] - a[1])
    if op == 'mul':
        return cut(a[0] * a[1])
    if op == 'neg':
        return cut(-a[0] if big else T(0) - a[0])
    if op == 'and':
        return cut(a[0] & a[1])
    if op == 'or':
        return cut(a[0] | a[1])
    if op == 'xor':
        return cut(a[0] ^ a[1])
    if op == 'not':
        return cut(a[0] ^ T(M))
    if op in ('shl', 'lshr', 'ashr'):
        x, k = a
        far = k >= T(w)
        k = pick(far, T(0), k)
        k = k if big else k.astype(np.uint64)
        if op == 'shl':
            return pick(far, T(0), cut(x << k)) if not big else cut(pick(far, 0, x << k))
        r = pick(far, T(0), x >> k)
        if op == 'lshr':
            return r if not big else cut(r)
        k2 = pick(far, T(w - 1), k)                                          # the sign bit all the way
        r = x >> k2
        s = (x >> T(w - 1)) != T(0)
        return cut(pick(s, r | (T(M) ^ (T(M) >> k2)), r))
    if op == 'concat':
        return cut((a[0] << T(wa[1])) | a[1]) if not big else cut(a[0] * (1 << wa[1]) + a[1])
    if op == 'extract':
        return cut(a[0] >> T(d.p[1])) if big or w < 64 else a[0]
    if op == 'zext':
        return a[0] if not big else cut(a[0])
    if op == 'sext':
        s = (a[0] >> T(wa[0] - 1)) != T(0)
        return cut(pick(s, a[0] + T(M - ((1 << wa[0]) - 1)), a[0]))
    if op in ('rol', 'ror', 'rolv', 'rorv'):
        if op in ('rol', 'ror'):
            k = d.p[0] % w
            k = (w - k) % w if op == 'ror' else k
            return a[0] if k == 0 else cut((a[0] << T(k)) | (a[0] >> T(w - k)))
        k = a[1] % T(w)
        k = pick(k == T(0), T(0), T(w) - k) if op == 'rorv' else k
        r = pick(k == T(0), T(w), k) if big else pick(k == T(0), T(1), k)
        return cut(pick(k == T(0), a[0], cut(a[0] << (r if not big else k)) | (a[0] >> (T(w) - r))))
    if op in ('udiv', 'urem', 'sdiv', 'srem'):
        x, y = a
        if op[0] == 's':
            top = T(1 << (w - 1))
            nx, ny = x >= top, y >= top
            ab = lambda v, s: pick(s, cut((0 if big else T(0)) - v), v)
            q = value(Node('udiv' if op == 'sdiv' else 'urem', (), None, w), [ab(x, nx), ab(y, ny)], wa, n)
            q = q.astype(object) if big and q.dtype != object else q
            return cut(ab(q, nx ^ ny if op == 'sdiv' else nx))
        z = y == T(0)
        y1 = pick(z, T(1), y)
        r = x // y1 if op == 'udiv' else x % y1
        return cut(pick(z, T(M) if op == 'udiv' else x, r))
    if op == 'ite':
        r = pick(a[0], a[1], a[2])
        return r.astype(np.uint64) if 0 < w <= 64 and r.dtype != np.uint64 else r
    if op == 'eq':
        r = a[0] == a[1]
    elif op == 'ne':
        r = a[0] != a[1]
    elif op in ('ule', 'ult', 'uge', 'ugt', 'sle', 'slt', 'sge', 'sgt'):
        x, y = a if op[0] == 'u' else (signed(a[0], wa[0]), signed(a[1], wa[0]))
        r = {'le': np.less_equal, 'lt': np.less, 'ge': np.greater_equal, 'gt': np.greater}[op[1:]](x, y)
    elif op == 'bnot':
        r = ~a[0]
    elif op == 'band':
        r = a[0] & a[1]
    elif op == 'bor':
        r = a[0] | a[1]
    elif op == 'bxor':
        r = a[0] ^ a[1]
    elif op == 'imp':
        r = ~a[0] | a[1]
    else:
        raise No(op)
    return r.astype(bool)


# ---------------------------------------------------------------- the conditions on single variables

def conjuncts(f, roots):
    out, todo = [], list(roots)[::-1]
    while todo:
        i = todo.pop()
        d = f.nodes[i]
        if d.op == 'band':
            todo += d.a[::-1]
        elif d.op == 'bnot' and f.nodes[d.a[0]].op == 'bor':
            todo += [f.add('bnot', (j,)) for j in f.nodes[d.a[0]].a[::-1]]
        elif d.op == 'bnot' and f.nodes[d.a[0]].op == 'bnot':
            todo.append(f.nodes[d.a[0]].a[0])
        elif d.op == 'bnot' and f.nodes[d.a[0]].op == 'imp':
            x, y = f.nodes[d.a[0]].a
            todo += [f.add('bnot', (y,)), x]
        else:
            out.append(i)
    return out


def reads(f, i, memo):
    if i not in memo:
        memo[i] = frozenset([i]) if f.nodes[i].op == 'var' else frozenset().union(*(reads(f, j, memo) for j in f.nodes[i].a))
    return memo[i]


def domains(f, parts):
    """{variable: [bits that are fixed: mask, their value, list of all values or None, groups of bits [(mask, their values)], least, greatest]},
    and the conditions that say no more than that. Least and greatest are for step 2 only"""
    dom, used, memo = {v: [0, 0, None, [], 0, (1 << max(f.nodes[v].w, 1)) - 1] for v in f.vars}, set(), {}
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 50_000))
    own = collections.defaultdict(list)
    for i in parts:
        r = reads(f, i, memo)
        if len(r) == 1:
            own[next(iter(r))].append(i)
    for v, conds in own.items():
        w = f.nodes[v].w
        if w == 0:
            continue
        if w <= SMALL:
            x = np.arange(1 << w, dtype=np.uint64)
            ok = np.logical_and.reduce(f.run({v: x}, conds))
            dom[v][2] = [int(t) for t in x[ok]]
            used.update(conds)
            continue
        half = 1 << (w - 1)
        ends = [-half, half - 1]                                              # as signed numbers
        for i in conds:
            d, no = f.nodes[i], False
            if d.op == 'bnot':
                d, no = f.nodes[d.a[0]], True
            if d.op[1:] in ('le', 'lt', 'ge', 'gt') and v in d.a and any(f.nodes[j].op == 'const' for j in d.a):
                o, c = d.op[1:], next(f.nodes[j].p for j in d.a if f.nodes[j].op == 'const')
                if d.a[1] == v:
                    o = {'le': 'ge', 'lt': 'gt', 'ge': 'le', 'gt': 'lt'}[o]
                if no:
                    o = {'le': 'gt', 'lt': 'ge', 'ge': 'lt', 'gt': 'le'}[o]
                c = c - (1 << w) if d.op[0] == 's' and c >= half else c
                c += (o == 'gt') - (o == 'lt')
                if d.op[0] == 's':
                    ends = [ends[0], min(ends[1], c)] if o[0] == 'l' else [max(ends[0], c), ends[1]]
                else:
                    dom[v][4:] = [dom[v][4], min(dom[v][5], c)] if o[0] == 'l' else [max(dom[v][4], c), dom[v][5]]
        if ends != [-half, half - 1] and dom[v][4:] == [0, (1 << w) - 1]:
            dom[v][4:] = ends
        for i in conds:
            d = f.nodes[i]
            if d.op == 'bnot' and f.nodes[d.a[0]].op == 'ne':
                d = Node('eq', f.nodes[d.a[0]].a)
            if d.op in ('eq', 'ule', 'ult'):
                x, c = d.a
                if f.nodes[x].op == 'const' and d.op == 'eq':
                    x, c = c, x
                if f.nodes[c].op != 'const':
                    continue
                c, dx = f.nodes[c].p, f.nodes[x]
                if d.op == 'eq':
                    mask = None
                    if x == v:
                        mask = (1 << w) - 1
                    elif dx.op == 'and' and v in dx.a and any(f.nodes[j].op == 'const' for j in dx.a):
                        mask = next(f.nodes[j].p for j in dx.a if f.nodes[j].op == 'const')
                    if mask is not None:
                        if c & ~mask or (dom[v][1] ^ c) & dom[v][0] & mask:
                            raise No('conditions that cannot hold')
                        dom[v][0] |= mask
                        dom[v][1] |= c
                        used.add(i)
                elif x == v:
                    top = c - (d.op == 'ult')
                    if top >= 0:
                        k = top.bit_length()
                        dom[v][0] |= (1 << w) - (1 << k)                      # a larger set of inputs when top is not 2^k - 1
                        if top == (1 << k) - 1:
                            used.add(i)
    return dom, used


# ---------------------------------------------------------------- step 2: inputs that satisfy everything

WHY = []                                      # why the last question got no input set
EARLIER = collections.deque(maxlen=64)        # assignments {name: value} that settled earlier questions


def points(f, dom, n, seed=1):
    rng, env = np.random.default_rng(seed), {}
    pool = {}
    for w, v in f.const:
        pool.setdefault(w, set()).update(x & ((1 << w) - 1) for x in (v, v + 1, v - 1, -v, ~v))
    vs = list(f.vars)
    k = len(vs)
    corner = lambda w: [0, 1, (1 << w) - 1, 1 << (w - 1), (1 << (w - 1)) - 1]
    grid = min(5 ** k, n // 4)
    for c, v in enumerate(vs):
        w = f.nodes[v].w
        if w == 0:
            env[v] = rng.random(n) < .5
            if n > 2 * grid:
                env[v][:grid] = np.arange(grid) // 5 ** min(c, 27) % 5 % 2 == 1
            continue
        fixed, val, every, groups, lo, hi = dom[v]
        if every is not None:
            if not every:
                return None
            x = rng.choice(np.array(every, dtype=np.uint64), n)
            m = min(n, len(every)) if k == 1 else 0
            x[:m] = np.array(every[:m], dtype=np.uint64)
            env[v] = x
            continue
        big = w > 64
        x = rng.integers(0, 1 << 64, n, dtype=np.uint64)
        x >>= rng.integers(0, min(w, 64), n, dtype=np.uint64) * (rng.random(n) < .5).astype(np.uint64)
        if big:
            x = x.astype(object)
            for _ in range((w - 1) // 64):
                x = x * (1 << 64) + rng.integers(0, 1 << 64, n, dtype=np.uint64).astype(object)
        cs = corner(w) + sorted(pool.get(w, ()))[:200] + [1 << b for b in range(w)] + [((1 << w) - 1) ^ (1 << b) for b in range(w)]
        cs = np.array(cs, dtype=object if big else np.uint64)
        at = rng.random(n) < .35
        x = np.where(at, cs[rng.integers(0, len(cs), n)], x)
        x[:grid] = cs[np.arange(grid) // 5 ** min(c, 27) % 5]
        M = (1 << w) - 1
        x = x & (M if big else np.uint64(M))
        if lo > 0 or lo < 0 or hi < M:                                      # a range: its ends, the numbers next to them, and inside
            if lo > hi:
                return None
            span = hi - lo + 1
            near = sorted({min(max(t, lo), hi) for t in (lo, hi, lo + 1, hi - 1, 0, 1, -1, (lo + hi) // 2)} | {t for t in [int(q) for q in cs] if lo <= t <= hi})
            inside = [lo + int(q) % span for q in rng.integers(0, 1 << 62, n)]
            t = [near[int(q)] if z else i for q, z, i in zip(rng.integers(0, len(near), n), rng.random(n) < .5, inside)]
            t[:grid] = [([lo, hi, min(lo + 1, hi), max(hi - 1, lo), min(max(0, lo), hi)])[i // 5 ** min(c, 27) % 5] for i in range(grid)]
            x = np.array([q & M for q in t], dtype=object if big else np.uint64)
        for mask, vals in groups:
            pick = np.array(vals, dtype=object if big else np.uint64)[rng.integers(0, len(vals), n)]
            x = (x & ((M ^ mask) if big else np.uint64(M ^ mask))) | pick
        if fixed:
            x = (x & ((M ^ fixed) if big else np.uint64(M ^ fixed))) | (val if big else np.uint64(val))
        env[v] = x
    same = rng.random(n) < .08                                           # two variables with one value: x == y matters often
    bv = [v for v in vs if f.nodes[v].w and dom[v][2] is None and not dom[v][0] and not dom[v][3] and dom[v][4] == 0 and dom[v][5] == (1 << f.nodes[v].w) - 1]
    for v in bv[1:]:
        if f.nodes[v].w == f.nodes[bv[0]].w:
            env[v] = np.where(same, env[bv[0]], env[v])
    old = [e for e in EARLIER if all(f.nodes[v].p in e for v in vs)]
    for j, e in enumerate(old[-min(len(old), n // 8):]):
        for v in vs:
            w = f.nodes[v].w
            env[v][-1 - j] = bool(e[f.nodes[v].p]) if w == 0 else e[f.nodes[v].p] & ((1 << w) - 1)
    return env


def at_point(f, env, j):
    return {v: int(env[v][j]) for v in f.vars}


def refute(f, parts, dom, n=4096):
    """{variable: value} that satisfies every part, or None"""
    env = points(f, dom, n)
    if env is None:
        return None
    if not f.vars:
        env = {}
    ok = None
    for r in f.run(env, parts):
        ok = r if ok is None else ok & r
    hit = np.flatnonzero(ok) if ok is not None else []
    return at_point(f, env, int(hit[0])) if len(hit) else None


# ---------------------------------------------------------------- step 3: which digits the pieces of a value read

class Cut(Exception):
    """these nodes are better seen as fresh variables"""


class Same(Exception):
    """the value does not depend on the input"""


class Sums:
    """each node as a sum mod 2^w of pieces (set of digits read, least value, greatest value, zeros at the end). A value is `exact` when the
    greatest values add up to less than 2^w: then the sum itself is the value, and it can be split where no carry crosses."""

    def __init__(self, f, dom, cuts):
        self.f, self.cuts, self.val, self.dom = f, cuts, {}, dom
        self.digits = []                      # (variable's node, all values of the digit, its bits): the first value is the one "0" stands for
        self.of = {}
        for v in list(f.vars) + sorted(cuts):
            w, out = f.nodes[v].w, []
            fixed, val, every, groups = dom[v][:4] if v in dom else (0, 0, None, ())
            if w == 0:
                raise No('a boolean variable')
            for mask, vals in [((1 << w) - 1, every)] if every is not None else groups:
                fixed |= mask
                if not vals:
                    raise No('no input at all')
                if len(vals) == 1:
                    out.append((frozenset(), vals[0], vals[0], tz(vals[0], w)))
                else:
                    g = 0
                    for x in vals:
                        g |= x
                    out.append((frozenset([len(self.digits)]), min(vals), max(vals), tz(g, w)))
                    self.digits.append((v, vals, mask))
            if every is None:
                if val:
                    out.append((frozenset(), val, val, tz(val, w)))
                for b in range(w):
                    if not fixed >> b & 1:
                        out.append((frozenset([len(self.digits)]), 0, 1 << b, b))
                        self.digits.append((v, [0, 1 << b], 1 << b))
            self.of[v] = out

    def few(self, s):
        """no more than 256 values for all these digits together"""
        n = 1
        for x in s:
            n *= len(self.digits[x][1])
            if n > 256:
                return False
        return True

    def tidy(self, t, w):
        """equal places together, 0 left out; what reads nothing is one constant"""
        d, c = {}, 0
        for s, lo, hi, z in t:
            if not s:
                if lo != hi:
                    raise No('a constant that is not worked out')
                c += lo
                continue
            if z >= w or hi == 0:
                continue
            if hi >> w:
                lo, hi = 0, (1 << w) - (1 << z)
            k = (s, z)
            if k in d:
                l0, h0 = d[k]
                lo, hi = lo + l0, hi + h0
                if hi >> w:
                    lo, hi = 0, (1 << w) - (1 << z)
            d[k] = (lo, hi)
        if len(d) > TERMS:
            raise No('too many pieces')
        c &= (1 << w) - 1
        if len(d) > 32:                                                     # many pieces that read the same few digits are one piece
            s = frozenset().union(*(k[0] for k in d))
            if self.few(s):
                z = min(k[1] for k in d)
                hi = sum(x[1] for x in d.values())
                return self.tidy([(s, 0, hi, z), (frozenset(), c, c, tz(c, w))], w)
        return [(s, lo, hi, z) for (s, z), (lo, hi) in d.items()] + ([(frozenset(), c, c, tz(c, w))] if c else [])

    def one(self, ts, w, lo=None, hi=None, z=None):
        """several pieces as one that reads all their digits"""
        s = frozenset().union(*(t[0] for t in ts))
        if len(s) > READ:
            raise No('a piece that reads too much')
        if not s:
            lo = hi = z = None
        return (s, sum(t[1] for t in ts) if lo is None else lo, sum(t[2] for t in ts) if hi is None else hi, min(t[3] for t in ts) if z is None else z)

    def fields(self, ts):
        """groups of pieces that share bit positions, lowest first: [(from bit, up to bit, pieces)]"""
        out, ts = [], [x for t in ts for x in ([t] if t[0] else [(t[0], 1 << b, 1 << b, b) for b in range(t[2].bit_length()) if t[2] >> b & 1])]
        for t in sorted(ts, key=lambda t: t[3]):
            if out and t[3] < out[-1][1]:
                g = out[-1]
                g[2].append(t)
                g[3] += t[2]
                g[1] = max(g[1], g[3].bit_length())
            else:
                out.append([t[3], t[2].bit_length(), [t], t[2]])
        k = len(out) - 1                       # a sum may have grown into the next group
        while k > 0:
            if k < len(out) and out[k - 1][1] > out[k][0]:
                a, b = out[k - 1], out.pop(k)
                a[2] += b[2]
                a[3] += b[3]
                a[1] = max(a[3].bit_length(), a[1])
                k = len(out)
            k -= 1
        return out

    def exact(self, i, use=None):
        """the pieces of node i when no carry leaves the top; else node i has to be one piece, or a fresh variable"""
        t, w = self.val[i], self.f.nodes[i].w
        if sum(x[2] for x in t) >> w == 0:
            return t
        s = frozenset().union(*(x[0] for x in t))
        if 0 < len(s) <= READ:
            z = min(x[3] for x in t)
            return [(s, 0, (1 << w) - (1 << z), z)]
        raise Cut(i)

    def bit(self, t, w, op, u):
        """and, or, xor of two exact values, field by field"""
        spans, side, out = [], [], []
        for a, b, g, k in sorted([(a, b, g, 0) for a, b, g, _ in self.fields(t)] + [(a, b, g, 1) for a, b, g, _ in self.fields(u)], key=lambda x: x[:2]):
            if spans and a < spans[-1][1]:
                spans[-1][1] = max(b, spans[-1][1])
            else:
                spans.append([a, b])
                side.append(([], []))
            side[-1][k].extend(g)
        for (a, b), (p, q) in zip(spans, side):
            if not p or not q:
                if op != 'and':
                    out += p or q
                continue
            if all(not x[0] for x in p + q):
                c, e = sum(x[1] for x in p), sum(x[1] for x in q)
                c = c & e if op == 'and' else c | e if op == 'or' else c ^ e
                out.append((frozenset(), c, c, tz(c, w)))
                continue
            if op == 'and':                    # with a constant that covers the field, or not
                for x, y in ((p, q), (q, p)):
                    if all(not s for s, *_ in y):
                        c = sum(lo for _, lo, _, _ in y)
                        full = (1 << b) - (1 << a)
                        if c & full == full:
                            out += x
                            break
                else:
                    x = self.one(p + q, w, 0, min(sum(t[2] for t in p), sum(t[2] for t in q)), max(min(t[3] for t in p), min(t[3] for t in q)))
                    out.append(x)
            else:
                z = min(t[3] for t in p + q)
                out.append(self.one(p + q, w, 0, (1 << b) - (1 << z), z))
        return out

    def low(self, t, w, k):
        """an exact value mod 2^k"""
        t = [x for x in t if x[3] < k]
        out = []
        for a, b, g, _ in self.fields(t):
            if b <= k:
                out += g
            else:
                z = min(x[3] for x in g)
                out.append(self.one(g, w, 0, (1 << k) - (1 << z), z))
        return out

    def down(self, t, w, k):
        """an exact value shifted right by k"""
        out = []
        for a, b, g, m in self.fields(t):
            if b <= k:
                continue
            if a >= k:
                out += [(s, lo >> k, hi >> k, z - k) for s, lo, hi, z in g]
                continue
            hi = [x for x in g if x[3] >= k]
            lo = [x for x in g if x[3] < k]
            out += [(s, l >> k, h >> k, z - k) for s, l, h, z in hi]
            if sum(x[2] for x in lo) >> k:
                x = self.one(lo, w)
                out.append((x[0], x[1] >> k, x[2] >> k, 0))
        return out

    def times(self, t, u, w):
        if all(not s for s, *_ in u) and len(u) <= 4:         # by a constant: one piece for each bit of it keeps the fields apart
            c = sum(x[1] for x in u) & ((1 << w) - 1)
            bits = [b for b in range(w) if c >> b & 1]
            if len(bits) * len(t) <= TERMS and len(bits) <= 12:
                return self.tidy([(s, lo << b, hi << b, z + b) for s, lo, hi, z in t for b in bits], w)
            return self.tidy([(s, lo * c, hi * c, z + tz(c, w)) for s, lo, hi, z in t], w)
        if len(t) * len(u) > 20 * TERMS:
            raise No('too many pieces')
        d = {}
        for s, lo, hi, z in t:
            for s2, lo2, hi2, z2 in u:
                if z + z2 < w:
                    k = (s | s2, z + z2)
                    a, b = lo * lo2, hi * hi2
                    if k in d:
                        a, b = a + d[k][0], b + d[k][1]
                    d[k] = (a, b)
        return self.tidy([(s, lo, hi, z) for (s, z), (lo, hi) in d.items()], w)

    def negate(self, t, w):
        return [(s, (-lo) % (1 << w), (-lo) % (1 << w), z) if not s else (s, 0, (1 << w) - (1 << z), z) for s, lo, hi, z in t]

    def invert(self, t, w):
        """all ones minus an exact value, field by field"""
        out, at = [], 0
        for a, b, g, _ in self.fields(t):
            x = self.one(g, w)
            full = (1 << b) - (1 << a)
            out.append((x[0], 0, full, a) if x[0] else (x[0], full - x[1], full - x[1], a))
            if a > at:
                out.append((frozenset(), (1 << a) - (1 << at), (1 << a) - (1 << at), at))
            at = b
        if at < w:
            out.append((frozenset(), (1 << w) - (1 << at), (1 << w) - (1 << at), at))
        return out

    def whole(self, *ts):
        """a function of several values as one piece: only what they read"""
        s = frozenset().union(*(x[0] for t in ts for x in t))
        if len(s) > READ:
            raise No('a piece that reads too much')
        if not s:
            raise Same
        return s

    def node(self, i):
        f, d = self.f, self.f.nodes[i]
        if i in self.of:
            return self.of[i]
        op, w, a = d.op, d.w, d.a
        C = lambda c, w: [(frozenset(), c, c, tz(c, w))] if c else []
        if op == 'const':
            return C(d.p, max(w, 1))
        V, W = self.val, [f.nodes[j].w for j in a]
        if op in ('add', 'sub'):
            for x, c in (a, a[::-1]) if op == 'add' else ():
                if f.nodes[c].op == 'const' and f.nodes[c].p and sum(y[2] for y in V[x]) + f.nodes[c].p >> w:
                    r = self.less(x, (1 << w) - f.nodes[c].p, w)              # x + 0xffd0 is x - 0x30
                    if r is not None:
                        return self.tidy(r, w)
            if op == 'sub' and f.nodes[a[1]].op == 'const' and f.nodes[a[1]].p:
                r = self.less(a[0], f.nodes[a[1]].p, w)
                if r is not None:
                    return r
            if op == 'sub' and f.nodes[a[0]].op == 'const':
                r = self.less(a[1], f.nodes[a[0]].p, w, True)
                if r is not None:
                    return self.tidy(r, w)
            return self.tidy(V[a[0]] + (V[a[1]] if op == 'add' else self.negate(V[a[1]], w)), w)
        if op == 'neg':
            return self.negate(V[a[0]], w)
        if op == 'mul':
            t, u = V[a[0]], V[a[1]]
            return self.times(u, t, w) if all(not x[0] for x in t) else self.times(t, u, w)
        if op == 'not':
            t = V[a[0]]
            if sum(x[2] for x in t) >> w == 0:
                try:
                    return self.invert(t, w)
                except No:
                    pass
            return self.tidy(self.negate(t, w) + C((1 << w) - 1, w), w)
        if op in ('and', 'or', 'xor'):
            t, u = self.exact(a[0]), self.exact(a[1])
            try:
                return self.tidy(self.bit(t, w, op, u), w)
            except No:
                raise self.cut_one(a)
        if op in ('shl', 'lshr', 'ashr'):
            k = f.nodes[a[1]]
            if k.op != 'const':
                if op == 'shl':
                    s = self.whole(V[a[1]])
                    return self.times(V[a[0]], [(s, 0, (1 << w) - 1, 0)], w)
                s = self.whole(V[a[0]], V[a[1]])
                return [(s, 0, (1 << w) - 1, 0)]
            k = k.p
            if op == 'shl':
                return self.tidy([(s, lo << k, hi << k, z + k) for s, lo, hi, z in V[a[0]]], w) if k < w else []
            if op == 'lshr':
                return self.tidy(self.down(self.exact(a[0]), w, k), w) if k < w else []
            t, k = self.exact(a[0]), min(k, w - 1)
            top = self.down(t, w, w - 1)
            return self.tidy(self.down(t, w, k) + self.times(top, C((1 << w) - (1 << (w - k)) if k else 0, w), w), w)
        if op == 'extract':
            hi, lo = d.p
            if lo == 0:                                                      # mod 2^w needs no exact value
                return self.tidy([x for x in V[a[0]]], w)
            return self.tidy(self.down(self.exact(a[0]), W[0], lo), w)
        if op == 'concat':
            return self.tidy([(s, l << W[1], h << W[1], z + W[1]) for s, l, h, z in V[a[0]]] + self.exact(a[1]), w)
        if op == 'zext':
            return self.exact(a[0])
        if op == 'sext':
            t = self.exact(a[0])
            return self.tidy(t + self.times(self.down(t, w, W[0] - 1), C((1 << w) - (1 << W[0]), w), w), w)
        if op in ('rol', 'ror'):
            k = d.p[0] % w
            k = (w - k) % w if op == 'ror' else k
            t = self.exact(a[0])
            return self.tidy([(s, l << k, h << k, z + k) for s, l, h, z in self.low(t, w, w - k)] + self.down(t, w, w - k), w) if k else t
        if op == 'ite':
            c, x, y = V[a[0]], V[a[1]], V[a[2]]
            if w == 0:
                return [(self.whole(c, x, y), 0, 1, 0)]
            s = frozenset().union(*(t[0] for t in c + x + y))
            if s and len(c) == 1 and self.few(s):
                hi = max(sum(t[2] for t in x), sum(t[2] for t in y))
                z = min((t[3] for t in x + y), default=w)
                return self.tidy([(s, 0, hi, z)], w)
            return self.tidy(y + self.times(self.tidy(x + self.negate(y, w), w), c, w), w)
        if w == 0:                                                          # true or false as 1 or 0
            if op in ('slt', 'sge') and f.nodes[a[1]].op == 'const' and f.nodes[a[1]].p == 0:
                t = self.down(self.exact(a[0]), W[0], W[0] - 1)
                return [(self.whole(t), 0, 1, 0)]
            if op in ('eq', 'ne') and W[0]:                                      # x & 8 == 0 reads the bits that can be set
                return [(self.whole(V[a[0]], V[a[1]]), 0, 1, 0)]
            return [(self.whole(*(V[j] for j in a)), 0, 1, 0)]
        return [(self.whole(*(V[j] for j in a)), 0, (1 << w) - 1, 0)]          # division, variable rotation: one piece

    def cut_one(self, a):
        """the operand of a bitwise operation to see as a variable: the one whose pieces read most"""
        size = lambda j: max((len(x[0]) for x in self.val[j]), default=0)
        js = [j for j in a if self.f.nodes[j].op not in ('const', 'var') and j not in self.cuts]
        if not js:
            raise No('a piece that reads too much')
        return Cut(max(js, key=size))

    def less(self, i, c, w, swap=False):
        """an exact value minus a constant (swap: the constant minus the value) when no field has to borrow"""
        t = self.val[i]
        if sum(x[2] for x in t) >> w:
            return None
        out, fs, g = [], self.fields(t), []
        for k, (a, _, more, _) in enumerate(fs):                            # a field may use the bits up to the next one
            a, g = (at, g + more) if g else (a, more)
            top = fs[k + 1][0] if k + 1 < len(fs) else w
            part = c & ((1 << top) - (1 << a))
            lo, hi = sum(x[1] for x in g), sum(x[2] for x in g)
            if part < hi if swap else part > lo:                               # it would borrow from the next: together with that one, then
                if k + 1 == len(fs):
                    return None
                at = a
                continue
            c ^= part
            if not part and not swap:
                out += g
                g = []
                continue
            try:
                x = self.one(g, w)
            except No:
                return None
            z = min(x[3], tz(part, w))
            out.append((x[0], part - hi, part - lo, z) if swap else (x[0], lo - part, hi - part, z))
            g = []
        return out + [(frozenset(), c, c, tz(c, w))] * bool(c) if swap else None if c else out

    def supports(self, l, r):
        """the sets of digits that the pieces of l - r read, the largest only"""
        return biggest({x[0] for x in self.get(l) + self.get(r)})

    def get(self, i):
        todo = [i]
        while todo:
            j = todo[-1]
            wait = [] if j in self.val or j in self.of else [k for k in self.f.nodes[j].a if k not in self.val]
            if wait:
                todo += wait
                continue
            todo.pop()
            hurry()
            if j not in self.val:
                try:
                    self.val[j] = self.node(j)
                except Same:                                                     # it reads nothing: work it out once
                    w = self.f.nodes[j].w
                    env = {v: np.array([x], dtype=object if self.f.nodes[v].w > 64 else np.uint64)
                           for v, x in {**{v: 0 for v in self.cuts}, **home(self.f, self.dom)}.items()}
                    c = int(self.f.run(env, [j])[0][0])
                    self.val[j] = [(frozenset(), c, c, tz(c, max(w, 1)))] if c else []
        return self.val[i]


class Xors(Sums):
    """each bit of a node as an exclusive or of pieces: the sets of digits they read"""

    def supports(self, l, r):
        need, todo = set(), [l, r]
        while todo:
            i = todo.pop()
            if i not in need:
                need.add(i)
                if i not in self.of:
                    todo += self.f.nodes[i].a
        size = 0
        for i in sorted(need):
            hurry()
            self.val[i] = self.bits(i)
            size += sum(len(b) for b in self.val[i])
            if size > 8 * TERMS:
                raise No('too many pieces')
        return biggest({s for b in self.val[l] + self.val[r] for s in b})

    def conj(self, p, q):
        if len(p) * len(q) > 4096:
            raise No('too many pieces')
        r = {s | t for s in p for t in q}
        if any(len(s) > READ for s in r):
            raise No('a piece that reads too much')
        return frozenset(r)

    def bits(self, i):
        f, d = self.f, self.f.nodes[i]
        op, w, a = d.op, d.w, d.a
        none, one = frozenset(), frozenset([frozenset()])
        if i in self.of:
            out = [none] * w
            for s, lo, hi, z in self.of[i]:
                for b in range(w):
                    if not s:
                        out[b] = one if hi >> b & 1 else out[b]
                    elif self.digits[next(iter(s))][2] >> b & 1:
                        out[b] = frozenset([s])
            return out
        if op == 'const':
            return [one if d.p >> b & 1 else none for b in range(max(w, 1))]
        x = [self.val[j] for j in a]
        n = max(w, 1)
        if op in ('xor', 'bxor', 'ne') and len(x[0]) == n:
            return [p | q for p, q in zip(*x)]
        if op in ('not', 'bnot'):
            return [p | one for p in x[0]]
        if op in ('and', 'band'):
            return [self.conj(p, q) for p, q in zip(*x)]
        if op in ('or', 'bor'):
            return [p | q | self.conj(p, q) for p, q in zip(*x)]
        if op == 'add' and all(not p or not q for p, q in zip(*x)):
            return [p | q for p, q in zip(*x)]
        if op in ('shl', 'lshr', 'ashr') and f.nodes[a[1]].op == 'const':
            k = min(f.nodes[a[1]].p, w)
            if op == 'shl':
                return [none] * k + x[0][:w - k]
            return x[0][k:] + [none if op == 'lshr' else x[0][-1]] * k
        if op == 'mul':
            for p, q in ((0, 1), (1, 0)):
                c = f.nodes[a[q]]
                if c.op == 'const' and c.p and c.p & (c.p - 1) == 0:
                    k = c.p.bit_length() - 1
                    return [none] * k + x[p][:w - k]
        if op == 'extract':
            return x[0][d.p[1]:d.p[0] + 1]
        if op == 'concat':
            return x[1] + x[0]
        if op == 'zext':
            return x[0] + [none] * (w - len(x[0]))
        if op == 'sext':
            return x[0] + [x[0][-1]] * (w - len(x[0]))
        if op in ('rol', 'ror'):
            k = d.p[0] % w
            k = (w - k) % w if op == 'ror' else k
            return x[0][w - k:] + x[0][:w - k]
        if op == 'ite':
            c = x[0][0]
            return [q | self.conj(c, p | q) for p, q in zip(x[1], x[2])]
        s = frozenset().union(*(s for v in x for b in v for s in b)) if x else none
        if len(s) > READ:
            raise No('a piece that reads too much')
        return [frozenset([s])] * n                                      # reads nothing: 0 or 1, and the set of no digits stands for both


def tz(x, w):
    return (x & -x).bit_length() - 1 if x else w


def biggest(sets):
    """without the sets that lie in another one"""
    out, inside = [], collections.defaultdict(list)
    for s in sorted(sets, key=len, reverse=True):
        if s and not any(s <= t for t in inside[next(iter(s))]):
            out.append(s)
            for x in s:
                inside[x].append(s)
    return out


def input_set(f, l, r, dom, kind):
    """(digits, sets, cuts): equality on every input whose digits outside one set are the first of their values decides it for all"""
    cuts = set()
    for _ in range(12):
        s = kind(f, dom, cuts)
        try:
            sets = s.supports(l, r)
        except Cut as c:
            j = c.args[0]
            if j in cuts or f.nodes[j].op in ('var', 'const') or f.nodes[j].w == 0:
                raise No('a piece that reads too much') from None
            cuts.add(j)
            continue
        total = 1
        for t in sets:
            n = 1
            for x in t:
                n *= len(s.digits[x][1])
            total += n - 1
            if total > POINTS:
                raise No('too many inputs')
        return s.digits, sets, cuts, total
    raise No('too many fresh variables')


def home(f, dom):
    """every variable with its digits at their first values"""
    return {v: dom[v][2][0] if dom[v][2] is not None else dom[v][1] | sum(vals[0] for _, vals in dom[v][3]) for v in f.vars}


def the_inputs(f, digits, sets, cuts, dom):
    """the inputs of input_set, as blocks of arrays for Formula.run"""
    vs = list(f.vars) + sorted(cuts)
    first = {**{v: 0 for v in vs}, **home(f, dom)}
    shapes = collections.defaultdict(list)
    for s in sets or [frozenset()]:
        s = sorted(s, key=lambda x: (len(digits[x][1]), x))
        shapes[tuple(len(digits[x][1]) for x in s)].append(s)
    for shape, group in shapes.items():
        n = 1
        for k in shape:
            n *= k
        step = max(1, CHUNK // n)
        for g in range(0, len(group), step):
            part = group[g:g + step]
            env = {}
            for v in vs:
                w = f.nodes[v].w
                env[v] = np.full(len(part) * n, first[v], dtype=object if w > 64 else np.uint64)
            cyc = np.arange(n)
            for c, s in enumerate(part):
                stride = 1
                for x in s:
                    v, vals, _ = digits[x]
                    env[v][c * n:c * n + n] ^= np.array([y ^ vals[0] for y in vals], dtype=env[v].dtype)[cyc // stride % len(vals)]
                    stride *= len(vals)
            yield env


class Never(Exception):
    """no input satisfies this condition"""


def literals(f, i, true, sums):
    """conditions that hold together exactly when node i is true (or false): [(node, truth)]. A comparison of a register with a constant falls
    apart into its fields"""
    out, todo = [], [(i, true)]
    while todo:
        i, true = todo.pop()
        d = f.nodes[i]
        if d.op == 'const':
            if bool(d.p) != true:
                raise Never
        elif d.op == 'bnot':
            todo.append((d.a[0], not true))
        elif d.op == ('band' if true else 'bor'):
            todo += [(k, true) for k in d.a]
        elif d.op == 'imp' and not true:
            todo += [(d.a[0], True), (d.a[1], False)]
        elif d.op == ('eq' if true else 'ne') and any(f.nodes[k].op == 'const' for k in d.a):
            x, c = d.a if f.nodes[d.a[1]].op == 'const' else d.a[::-1]
            equals(f, x, f.nodes[c].p, todo, out, sums)
        else:
            out.append((i, true))
    return out


def equals(f, x, c, todo, out, sums):
    """node x is the constant c: what that says, as further questions (todo) or conditions (out)"""
    d = f.nodes[x]
    a, w = d.a, d.w
    C = lambda v, w: f.add('const', (), v, w)
    if w == 0:
        todo.append((x, bool(c)))
    elif d.op == 'const':
        if d.p != c:
            raise Never
    elif d.op == 'zext':
        if c >> f.nodes[a[0]].w:
            raise Never
        equals(f, a[0], c, todo, out, sums)
    elif d.op == 'concat':
        k = f.nodes[a[1]].w
        equals(f, a[0], c >> k, todo, out, sums)
        equals(f, a[1], c & ((1 << k) - 1), todo, out, sums)
    elif d.op == 'not':
        equals(f, a[0], c ^ ((1 << w) - 1), todo, out, sums)
    elif (d.op == 'or' and c == 0) or (d.op == 'and' and c == (1 << w) - 1):
        equals(f, a[0], c, todo, out, sums)
        equals(f, a[1], c, todo, out, sums)
    elif d.op == 'ite' and all(f.nodes[k].op == 'const' for k in a[1:]):
        p, q = (f.nodes[k].p == c for k in a[1:])
        if not p and not q:
            raise Never
        if p != q:
            todo.append((a[0], p))
    else:
        fields = []
        try:
            t = sums.get(x)
            if sum(y[2] for y in t) >> w == 0:
                fields = sums.fields(t)
        except (No, Cut):
            pass
        if len(fields) > 1:
            for lo, hi, _, _ in fields:
                m = (1 << hi) - (1 << lo)
                out.append((f.add('eq', (f.add('and', (x, C(m, w)), None, w), C(c & m, w))), True))
                c &= ~m
            if c:
                raise Never
        else:
            out.append((f.add('eq', (x, C(c, w))), True))


class Cases:
    """is l == r for all inputs, under the conditions known so far? Settled conditions are filled in, others split into cases"""

    def __init__(self, f, parts, limit=600):
        self.f, self.parts, self.left, self.total = f, parts, limit, 0

    def small(self, sums, i):
        """the digits a condition reads, all of one variable"""
        d = sorted(set().union(*(x[0] for x in sums.get(i))))
        if len({sums.digits[k][0] for k in d}) > 1:
            raise No('a condition on two variables')
        n = 1
        for k in d:
            n *= len(sums.digits[k][1])
        if n > 1 << 14:
            raise No('a condition that reads too much')
        return d

    def table(self, dom, sums, lits, ds):
        """the values of the digits ds (of one variable) and where the conditions hold, which read nothing else"""
        v = sums.digits[ds[0]][0]
        w = self.f.nodes[v].w
        x, mask = np.zeros(1, dtype=object if w > 64 else np.uint64), 0
        for k in ds:
            _, vals, m = sums.digits[k]
            x = (x[:, None] | np.array(vals, dtype=x.dtype)[None, :]).ravel()
            mask |= m
        env = {u: np.full(len(x), h, dtype=object if self.f.nodes[u].w > 64 else np.uint64) for u, h in home(self.f, dom).items()}
        env[v] = env[v] & (((1 << w) - 1) ^ mask if w > 64 else np.uint64(((1 << w) - 1) ^ mask)) | x
        ok = np.ones(len(x), dtype=bool)
        for (_, true), r in zip(lits, self.f.run(env, [i for i, _ in lits])):
            ok &= r == true
        return v, mask, x, ok

    def known(self, dom, sums, i, true):
        """(True, _): node i is `true` for all inputs left. (False, _): for none. (None, the conditions that would make it so, or None)"""
        try:
            lits = literals(self.f, i, true, sums)
        except Never:
            return False, None
        open_, sure = [], True
        for l in lits:
            try:
                ds = self.small(sums, l[0])
            except (No, Cut):
                sure = False
                continue
            if ds:
                ok = self.table(dom, sums, [l], ds)[3]
                yes, no = ok.all(), not ok.any()
            else:                                                            # it reads nothing that is still open
                yes = bool(sum(x[1] for x in sums.get(l[0]))) == l[1]
                no = not yes
            if no:
                return False, None
            if not yes:
                open_.append((l, ds))
        if sure and not open_:
            return True, None
        return None, open_ if sure else None

    def narrow(self, dom, sums, lits):
        """the domains where all these conditions hold too"""
        groups = []
        for l, ds in lits:
            ds, ls, rest = set(ds), [l], []
            for g in groups:
                if g[0] & ds:
                    ds |= g[0]
                    ls += g[1]
                else:
                    rest.append(g)
            groups = rest + [(ds, ls)]
        dom = {v: list(x) for v, x in dom.items()}
        found = []
        for ds, ls in groups:
            n = 1
            for k in ds:
                n *= len(sums.digits[k][1])
            if n > 1 << 16:
                raise No('a condition that reads too much')
            found.append(self.table(dom, sums, ls, sorted(ds)))
        for v, mask, x, ok in found:
            vals = [int(t) for t in x[ok]]
            if not vals:
                raise Never
            if dom[v][2] is not None:
                dom[v][2] = vals
                continue
            dom[v][3] = [g for g in dom[v][3] if not g[0] & mask]
            if len(vals) == 1:
                dom[v][0] |= mask
                dom[v][1] |= vals[0]
            else:
                dom[v][3].append((mask, vals))
        return dom

    def simpler(self, dom, l, r):
        """both sides with every settled condition filled in, and the conditions that can be split"""
        f = self.f
        new, open_, sums = {}, [], Sums(f, dom, set())
        for i in cone(f, (l, r)):
            d = f.nodes[i]
            if not d.a:
                new[i] = i
                continue
            a = tuple(new[k] for k in d.a)
            if d.op == 'ite' and f.nodes[a[0]].op == 'const':
                new[i] = a[1] if f.nodes[a[0]].p else a[2]
                continue
            j = f.add(d.op, a, d.p, d.w)
            if all(f.nodes[k].op == 'const' for k in a):
                j = f.add('const', (), int(f.run({}, [j])[0][0]), d.w)
            elif d.w == 0:
                for true in (True, False):
                    k, lits = self.known(dom, sums, j, true)
                    if k is not None:
                        j = f.add('const', (), int(k == true), 0)
                        break
                    if lits:
                        open_.append((len(lits), j, true, lits))
            new[i] = j
        return new[l], new[r], open_, sums

    def settle(self, dom, l, r):
        """None when l == r for every input of the domains, or an input where it is not. No: this can't tell"""
        self.left -= 1
        if self.left < 0:
            raise No('too many cases')
        l, r, open_, sums = self.simpler(dom, l, r)
        if l == r:
            self.total += 1
            return None
        e = None
        for kind in (Sums, Xors):
            try:
                p, n = compare(self.f, self.parts, l, r, dom, kind)
                self.total += n
                return p
            except No as x:
                e = e or x
        if not open_:
            raise e
        _, _, _, lits = min(open_, key=lambda x: (-x[0], x[1]))               # the one that says most, when it holds
        for (i, true), ds in lits:                                           # one of the conditions fails
            try:
                d2 = self.narrow(dom, sums, [((i, not true), ds)])
            except Never:
                continue
            p = self.settle(d2, l, r)
            if p is not None:
                return p
        try:
            d2 = self.narrow(dom, sums, lits)                                    # or all of them hold
        except Never:
            return None
        return self.settle(d2, l, r)


def given(f, parts, dom, used):
    """the domains narrowed by every part that is made of small conditions on one variable; those parts say no more than that then"""
    memo = {}
    for i in parts:
        if i in used or len(reads(f, i, memo)) > 1 and len(cone(f, [i])) > 200:      # the question itself, not a condition
            continue
        c = Cases(f, parts)
        sums = Sums(f, dom, set())
        k, lits = c.known(dom, sums, i, True)
        if k is False:
            raise Never
        if k or lits:
            if lits:
                try:
                    dom = c.narrow(dom, sums, lits)
                except No:
                    continue
            used.add(i)
    return dom


def cone(f, roots):
    need, todo = set(), list(roots)
    while todo:
        i = todo.pop()
        if i not in need:
            need.add(i)
            todo += f.nodes[i].a
    return sorted(need)


def compare(f, parts, l, r, dom, kind):
    """(None, number of inputs) when an input set shows l == r, (input, number) when they differ; No otherwise"""
    digits, sets, cuts, n = input_set(f, l, r, dom, kind)
    for env in the_inputs(f, digits, sets, cuts, dom):
        hurry()
        x, y = f.run(env, (l, r))
        hit = np.flatnonzero(x != y)
        if len(hit):
            for j in hit[:64] if not cuts else ():
                p = at_point(f, env, int(j))
                if holds(f, parts, p):
                    return p, n
            raise No('the inputs show a difference where the conditions do not hold, or for a value a fresh variable never has')
    return None, n


def all_inputs(f, parts, dom):
    """try everything, when there is little enough of it"""
    if any(not f.nodes[v].w for v in f.vars):
        return None
    s, n = Sums(f, dom, set()), 1
    for _, vals, _ in s.digits:
        n *= len(vals)
        if n * len(f.nodes) > ALL:
            return None
    for env in the_inputs(f, s.digits, [frozenset(range(len(s.digits)))], (), dom):
        hurry()
        ok = np.logical_and.reduce(f.run(env, parts))
        if ok.any():
            return 'sat', at_point(f, env, int(np.flatnonzero(ok)[0]))
    return 'unsat', n


def decide(f, parts, dom, used):
    """('sat', {variable: value}), ('unsat', how many inputs) or None: is there a part that never holds?"""
    WHY.clear()
    try:
        got = all_inputs(f, parts, dom)
        if got:
            return got
    except No as e:
        WHY.append(str(e))
    for i in parts:
        if i in used:
            continue
        c = Cases(f, parts)
        try:
            for l, r in different(f, i):
                p = c.settle(dom, l, r)
                if p is not None:
                    return 'sat', p
            return 'unsat', c.total
        except No as e:
            WHY.append(str(e))
    return None


def different(f, i):
    """pairs of nodes: node i holds exactly where one of the pairs differs"""
    out, todo = [], [(i, False)]
    while todo:
        j, neg = todo.pop()
        d = f.nodes[j]
        if d.op == 'bnot':
            todo.append((d.a[0], not neg))
        elif d.op == ('band' if neg else 'bor'):
            todo += [(k, neg) for k in d.a]
        elif d.op == ('eq' if neg else 'ne') and f.nodes[d.a[0]].w:
            out.append(d.a)
        else:
            out.append((j, f.add('const', (), int(neg), 0)))                      # differs from false (or from true)
    return out


def holds(f, parts, p):
    env = {v: np.array([bool(x)]) if f.nodes[v].w == 0 else np.array([x], dtype=object if f.nodes[v].w > 64 else np.uint64) for v, x in p.items()}
    return all(bool(r[0]) for r in f.run(env, parts))


# ---------------------------------------------------------------- the steps together

def quick(assertions, yes=True, seconds=10):
    """('sat', [(z3 variable, value)]), ('unsat', number of inputs) or (None, why): without a solver"""
    BY[0] = time.perf_counter() + seconds
    try:
        f = Formula(list(assertions))
        parts = conjuncts(f, f.roots)
        with np.errstate(all='ignore'):
            dom, used = domains(f, parts)
            none = [v for v in f.vars if dom[v][2] == []]
            if none:
                return 'unsat', 1 << f.nodes[none[0]].w          # every value of one variable tried
            if all(f.nodes[v].w for v in f.vars) and len(parts) > 1:
                try:
                    dom = given(f, parts, dom, used)
                except Never:
                    return 'unsat', 1
                except No:
                    pass
            p = refute(f, parts, dom)
            got = ('sat', p) if p is not None else decide(f, parts, dom, used) if yes else None
        if got is None or got[0] == 'sat' and f.loose:
            if 'out of time' in WHY:
                return None, 'out of time'
            return None, 'no input satisfies it, and ' + (WHY[-1] if WHY else 'it does not compare two sides')
        if got[0] == 'sat':
            EARLIER.append({f.nodes[v].p: x for v, x in got[1].items()})
            return 'sat', [(f.vars[v], x) for v, x in got[1].items()]
        return got
    except No as e:
        return None, str(e)


def highest(conditions, e, bound, n=4096):
    """(value, [(variable, value)]) of an input with the greatest signed value of e among the inputs tried; at once when one reaches `bound`"""
    try:
        f = Formula([*conditions, e])
        parts = conjuncts(f, f.roots[:-1])
        with np.errstate(all='ignore'):
            env = points(f, domains(f, parts)[0], n)
            if env is None:
                return None
            ok = np.logical_and.reduce(f.run(env, parts))
            x = f.run(env, [f.roots[-1]])[0]
    except No:
        return None
    w = e.size()
    best = None
    for j in np.flatnonzero(ok):
        v = int(x[j])
        v -= (v >> (w - 1)) << w
        if best is None or v > best[0]:
            best = v, j
            if v >= bound:
                break
    return best and (best[0], [(f.vars[u], y) for u, y in at_point(f, env, int(best[1])).items()])


class Quick(z3.Solver):
    """z3.Solver with the steps of this module in check(). .how says which one answered: 'z3', 'an input' or 'N inputs decide'"""
    how, logic, limit = '', None, 4294967295          # z3's "no limit"

    def set(self, *a, **k):
        for x, y in list(k.items()) + list(zip(a[::2], a[1::2])):
            if x == 'timeout':
                self.limit = y
        super().set(*a, **k)

    def check(self, *a):
        self.how, self.found = 'z3', None
        if a:
            return super().check(*a)
        asked = list(self.assertions())                  # as given: z3 rewrites them while it works, and hides the pieces
        super().set('timeout', min(FIRST, self.limit))
        try:
            r = super().check()
        finally:
            super().set('timeout', self.limit)
        if r != z3.unknown or self.limit <= FIRST:
            return r
        for seconds, ms in SHARES:                       # by turns, so that neither side can cost much more than it saves
            kind, what = quick(asked, seconds=seconds)
            if kind == 'unsat':
                self.how = f'{what} inputs decide'
                return z3.unsat
            if kind == 'sat':
                t = z3.Solver()                          # the same assertions with every variable given: z3 only evaluates
                t.add(*asked)
                t.add(*[(v if x else z3.Not(v)) if z3.is_bool(v) else v == x for v, x in what])
                if t.check() == z3.sat:
                    self.how, self.found = 'an input', t.model()
                    return z3.sat
            t = z3.SolverFor(self.logic) if self.logic else z3.Solver()      # a new one: asked twice, z3 changes to a slower method
            last = what != 'out of time'
            t.set('timeout', self.limit if last or ms is None else min(self.limit, ms))
            t.add(*asked)
            r = t.check()
            if r == z3.sat:
                self.found = t.model()
            if last or r != z3.unknown:
                return r
        return r

    def model(self):
        return super().model() if self.found is None else self.found


def Solver(logic=None):
    """use it where z3.Solver() or z3.SolverFor(logic) stood"""
    s = z3.SolverFor(logic) if logic else z3.Solver()
    s.__class__, s.logic = Quick, logic
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa canary', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*', help='SMT-LIB files (bit-vectors)')
    ap.add_argument('--lhs')
    ap.add_argument('--rhs')
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--timeout', type=int, default=10000, help='for z3 alone, in ms (default 10000)')
    a = ap.parse_args(argv)
    todo = [(p, list(z3.parse_smt2_file(p))) for p in a.files]
    if a.lhs or a.rhs:
        if not (a.lhs and a.rhs):
            ap.error('--lhs and --rhs go together')
        import ast
        names = {n.id for t in (a.lhs, a.rhs) for n in ast.walk(ast.parse(t, mode='eval')) if isinstance(n, ast.Name)} - {'LShR', 'If'}
        env = {n: z3.BitVec(n, a.width) for n in names}
        num = lambda v: z3.BitVecVal(v, a.width) if isinstance(v, int) else v
        env.update(LShR=z3.LShR, If=lambda c, x, y: z3.If(c, num(x), num(y)), __builtins__={})
        l, r = (eval(compile(ast.parse(t, mode='eval'), t, 'eval'), env) for t in (a.lhs, a.rhs))
        todo.append((f'{a.lhs} == {a.rhs}, {a.width} bits', [l != r]))
    if not todo:
        ap.error('a file, or --lhs and --rhs')
    for name, asserts in todo:
        t0 = time.perf_counter()
        kind, what = quick(asserts)
        t1 = time.perf_counter()
        s = z3.Solver()
        s.set('timeout', a.timeout)
        s.add(*asserts)
        r = s.check()
        t2 = time.perf_counter()
        say = f'unsat: {what:,} inputs decide it' if kind == 'unsat' else 'sat: ' + ', '.join(f'{v} = {x:#x}' for v, x in what) if kind == 'sat' else f'no quick answer ({what})'
        print(f'{name}\n  {say}  [{(t1 - t0) * 1e3:.1f} ms]\n  z3 alone: {r}  [{(t2 - t1) * 1e3:.1f} ms]')
        if kind and r != z3.unknown and str(r) != kind:
            sys.exit('THE TWO DISAGREE: a bug in santa canary')
    return 0


if __name__ == '__main__':
    sys.exit(main())
