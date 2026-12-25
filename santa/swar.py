"""santa swar: prove a SWAR (SIMD within a register) straight-line program exact, by bounds.

A 64-bit register holding small fields is written as a linear form  V = sum c_j x_j  over unknown
nonnegative integers x_j <= m_j (the fields' bounds, the program's precondition). Every step keeps the
form exact or refuses:

  * add, multiply by a constant: coefficients add or scale; mod 2^64 a coefficient is reduced, which is
    exact because (c x) mod 2^64 = ((c mod 2^64) x) mod 2^64. The form stays the register's value as long
    as sum c_j m_j < 2^64 (no wrap), which is checked after every step.
  * shift right by k, and masking a run of bits [a, b): the field is exactly  sum (c_j >> a) x_j  over the
    terms with 2^a | c_j and 2^b not dividing ... when the terms split into
        low   (their sum is < 2^a at its largest, so no carry reaches bit a),
        mid   (2^a divides c_j, and sum (c_j / 2^a) m_j < 2^(b-a), so the field never overflows),
        high  (2^b divides c_j: they live above the field).
    If some term fits none of the three, the tool reports which and stops: the program may still be
    right, but not provably so by bounds alone.

This is the "every lane stays in range" proof (Chapter 15, Theorem 15.6 and the known-bits avenue N10),
mechanised for programs like Day 7's eight-digit parser.
"""
import argparse
import sys

W = 64


class Unprovable(Exception):
    pass


class Form:
    def __init__(self, terms, bounds, note='', w=W):
        self.w = w
        self.mod = 1 << w
        self.t = {v: c % self.mod for v, c in terms.items() if c % self.mod}
        self.b = bounds
        self.check(note)

    def max(self):
        return sum(c * self.b[v] for v, c in self.t.items())

    def check(self, note):
        if self.max() >= self.mod:
            raise Unprovable(f'{note or "a step"} may wrap past 2^{self.w}: largest value {self.max():#x}')

    def __add__(self, o):
        t = dict(self.t)
        for v, c in o.t.items():
            t[v] = t.get(v, 0) + c
        return Form(t, self.b, 'an addition', self.w)

    def __mul__(self, k):
        return Form({v: c * k for v, c in self.t.items()}, self.b, f'the multiply by {k:#x}', self.w)

    __rmul__ = __mul__

    def field(self, a, b):
        """bits [a, b) of the value, as a form shifted down by a (b = the width means the top)."""
        # split every coefficient: c = (c mod 2^a) + 2^a * mid + 2^b * high; the high part is above the field
        lo = {v: c % (1 << a) for v, c in self.t.items() if c % (1 << a)}
        f = {v: (c >> a) % (1 << (b - a)) for v, c in self.t.items() if (c >> a) % (1 << (b - a))}
        lowmax = sum(c * self.b[v] for v, c in lo.items())
        if lowmax >= (1 << a):
            raise Unprovable(f'bits below {a} reach {lowmax:#x}: a carry may cross into bit {a} '
                             f'(terms {", ".join(lo)})')
        fmax = sum(c * self.b[v] for v, c in f.items())
        if fmax >= (1 << (b - a)):
            raise Unprovable(f'the field [{a},{b}) can reach {fmax:#x}: it overflows into bit {b}')
        return Form(f, self.b, 'a field', self.w)

    def __rshift__(self, k):
        return self.field(k, self.w)

    def __and__(self, mask):
        out = Form({}, self.b, w=self.w)
        i = 0
        while i < self.w:
            if mask >> i & 1:
                j = i
                while j < self.w and mask >> j & 1:
                    j += 1
                out = out + Form({v: c << i for v, c in self.field(i, j).t.items()}, self.b, 'a mask', self.w)
                i = j
            else:
                i += 1
        return out

    def show(self):
        return ' + '.join(f'{c}*{v}' for v, c in sorted(self.t.items(), key=lambda kv: -kv[1])) or '0'


# ---------------------------------------------------------------- full width: the same programs as z3 bit-vectors

_SMT = None        # while set (smt_prove), fields() and const() build z3 registers: {'vars': {name: bv}, 'pre': [...]}


class Sym:
    """A register as a z3 bit-vector term: the same operators as Form, with no bounds argument; used to decide at full
    width (QF_BV) what the bounds leave undecided (proposal P3)."""

    def __init__(self, term, w):
        self.term, self.w = term, w

    def _z(self, o):
        import z3
        return o.term if isinstance(o, Sym) else z3.BitVecVal(o, self.w)

    def __add__(self, o):
        return Sym(self.term + self._z(o), self.w)

    __radd__ = __add__

    def __mul__(self, k):
        return Sym(self.term * self._z(k), self.w)

    __rmul__ = __mul__

    def field(self, a, b):
        import z3
        return Sym(z3.LShR(self.term, a) & ((1 << (b - a)) - 1), self.w)

    def __rshift__(self, k):
        import z3
        return Sym(z3.LShR(self.term, k), self.w)

    def __and__(self, m):
        return Sym(self.term & self._z(m), self.w)


def smt_prove(name, off=(), timeout_ms=120000):
    """Decide the example at full width with z3 (QF_BV): for every input meeting the precondition (each field at
    most its bound), every result equals its expected linear form mod 2^w. `off`: masks switched off, as in --prune.
    Returns ('proved', None), ('counterexample', {field: value}), ('timeout', None) or ('unsupported', why)."""
    global _SMT
    import z3
    _OFF.clear()
    _OFF.update(off)
    _SMT = {'vars': {}, 'pre': []}
    try:
        if name in EXAMPLES:
            _, r, want = EXAMPLES[name]()
            results = [('result', r, want)]
        elif FORMS.get(name):
            _, results, _ = FORMS[name]()
        else:
            return 'unsupported', 'no program for this example'
        vars_, pre = _SMT['vars'], _SMT['pre']
    except (AttributeError, TypeError) as e:
        return 'unsupported', f'the example builds forms directly ({e})'
    finally:
        _SMT = None
        _OFF.clear()
    bad = []
    for label, f, want in results:
        if not isinstance(f, Sym):
            return 'unsupported', 'the example builds forms directly'
        exp = z3.BitVecVal(0, f.w)
        for v, c in want.items():
            exp = exp + (z3.BitVecVal(c, f.w) if v == '1' else z3.ZeroExt(f.w - vars_[v].size(), vars_[v]) * c
                         if vars_[v].size() < f.w else vars_[v] * c)
        bad.append(f.term != exp)
    from . import canary
    sv = canary.Solver()
    sv.set('timeout', timeout_ms)
    sv.add(*pre)
    sv.add(z3.Or(bad))
    r = sv.check()
    if r == z3.unsat:
        return 'proved', None
    if r == z3.sat:
        m = sv.model()
        return 'counterexample', {n: m.eval(v, model_completion=True).as_long() for n, v in vars_.items()}
    return 'timeout', None


def fields(names, width, bound, w=W, at=None):
    """A register of fields: names[i] in bits [width*i, width*(i+1)) (or at bit at[i]), each at most `bound`
    (a number, or a list with one bound per field)."""
    bl = bound if isinstance(bound, (list, tuple)) else [bound] * len(names)
    bounds = {n: b for n, b in zip(names, bl)}
    pos = at or [width * i for i in range(len(names))]
    if _SMT is not None:
        import z3
        term = z3.BitVecVal(0, w)
        for n, p_, b in zip(names, pos, bl):
            x = z3.BitVec(n, w)
            _SMT['vars'][n] = x
            _SMT['pre'].append(z3.ULE(x, b))
            term = term + (x << p_)
        return Sym(term, w), bounds
    return Form({n: 1 << p for n, p in zip(names, pos)}, bounds, w=w), bounds


def const(value, bounds, w=W):
    """A known constant, as a term of a variable fixed at 1."""
    bounds['1'] = 1
    if _SMT is not None:
        import z3
        return Sym(z3.BitVecVal(value, w), w)
    return Form({'1': value}, bounds, w=w)


# ---------------------------------------------------------------- masks that the pruner may switch off

_OFF = set()


def mask(f, m, tag):
    """f & m, unless the pruner has switched this mask off (then f unchanged)."""
    return f if tag in _OFF else f & m


# ---------------------------------------------------------------- Day 7's digits8

def day7_digits8():
    """advent_of_lean Day 7, perf/day07_fast.c digits8: eight digit values, first in the low byte."""
    names = [f'd{i}' for i in range(8)]
    d, _ = fields(names, 8, 9)
    steps = []
    d = d * 10 + (d >> 8)
    steps.append(('d = d*10 + (d >> 8)', d))
    a = mask(d, 0x000000FF000000FF, 'a') * (100 + (1000000 << 32))
    steps.append(('a = (d & 0x000000FF000000FF) * (100 + 10^6 << 32)', a))
    b = mask(d >> 16, 0x000000FF000000FF, 'b') * (1 + (10000 << 32))
    steps.append(('b = ((d >> 16) & 0x000000FF000000FF) * (1 + 10^4 << 32)', b))
    r = (a + b) >> 32
    steps.append(('r = (a + b) >> 32', r))
    want = {f'd{i}': 10 ** (7 - i) for i in range(8)}
    return steps, r, want


def day7_digits8_lemire():
    """The well-known three-multiply form (masks 0x0F, 0x00FF, 0x0000FFFF; 2561, 6553601, 42949672960001),
    on the same precondition, for comparison."""
    names = [f'd{i}' for i in range(8)]
    v, _ = fields(names, 8, 9)
    steps = []
    v = (mask(v, 0x0F0F0F0F0F0F0F0F, 'm1') * 2561) >> 8
    steps.append(('v = ((v & 0x0F..0F) * 2561) >> 8', v))
    v = (mask(v, 0x00FF00FF00FF00FF, 'm2') * 6553601) >> 16
    steps.append(('v = ((v & 0x00FF..00FF) * 6553601) >> 16', v))
    v = (mask(v, 0x0000FFFF0000FFFF, 'm3') * 42949672960001) >> 32
    steps.append(('v = ((v & 0x0000FFFF0000FFFF) * 42949672960001) >> 32', v))
    want = {f'd{i}': 10 ** (7 - i) for i in range(8)}
    return steps, v, want


def day1_ids():
    """advent_of_lean Day 1, perf/day01_tricks.c SWAR_IDS: two records "abc\\n" "def\\n" in one word. After the
    subtraction of 0x0A3030300A303030 (exact on a valid word: see `day1-valid`), bytes 0-2 and 4-6 hold
    the digits and bytes 3 and 7 hold 0."""
    names = ['a', 'b', 'c', 'd', 'e', 'f']
    x, _ = fields(names, 8, 9, at=[0, 8, 16, 32, 40, 48])
    v = x * 0x0A01
    z = mask(v, 0x00FF00FF00FF00FF, 'pairs') * 0x640001
    id0 = mask(z >> 16, 1023, 'id0')
    id1 = mask(z >> 48, 1023, 'id1')
    steps = [("V = X' * 0x0A01", v), ('Z = (V & 0x00FF00FF00FF00FF) * 0x640001', z),
             ('id0 = (Z >> 16) & 1023', id0), ('id1 = (Z >> 48) & 1023', id1)]
    return steps, [('id0', id0, {'a': 100, 'b': 10, 'c': 1}), ('id1', id1, {'d': 100, 'e': 10, 'f': 1})], \
        'every digit byte 0..9 (bytes 3 and 7 are the newlines, 0 after the subtraction)'


def day6_token():
    """advent_of_lean Day 6, perf/day06_fast.c token_value and window_value, in 32 bits: the last digit is
    byte 3; bytes before the first digit are already cleared to 0 (proved separately, `day6-token-classes`)."""
    names = ['d0', 'd1', 'd2', 'd3']
    v, _ = fields(names, 8, 9, w=32)
    v = mask(v * 10 + (v >> 8), 0x00ff00ff, 'pairs')
    r = mask((v * 0x640001) >> 16, 0xffff, 'out')
    return [('v = (v*10 + (v >> 8)) & 0x00ff00ff', v), ('r = (v * 0x640001) >> 16 & 0xffff', r)], \
        [('value', r, {'d0': 1000, 'd1': 100, 'd2': 10, 'd3': 1})], 'every byte 0..9 (a cleared byte is 0)'


def day6_token_avx512():
    """The AVX-512 form of the same (convert in day06_fast.c): vpmaddubsw with bytes (10, 1), then vpmaddwd
    with words (100, 1). vpmaddubsw saturates at 32767, so the proof is that no pair gets near it."""
    names = ['d0', 'd1', 'd2', 'd3']
    b = {n: 9 for n in names}
    p0 = Form({'d0': 10, 'd1': 1}, b, 'vpmaddubsw pair 0', w=16)
    p1 = Form({'d2': 10, 'd3': 1}, b, 'vpmaddubsw pair 1', w=16)
    if max(p0.max(), p1.max()) > 32767:
        raise Unprovable('vpmaddubsw may saturate')
    r = Form({v: 100 * c for v, c in p0.t.items()}, b, 'vpmaddwd', w=32) + Form(p1.t, b, w=32)
    return [('vpmaddubsw (10, 1): pair 0, at most 99 < 32767', p0), ('pair 1', p1), ('vpmaddwd (100, 1)', r)], \
        [('value', r, {'d0': 1000, 'd1': 100, 'd2': 10, 'd3': 1})], 'every byte 0..9'


def gather8():
    """Day 4 nl_mask8 and Day 6 token_ends: one bit per byte (bit 0) gathered into the top byte by
    0x0102040810204080. No two partial products land on the same bit, so nothing carries."""
    names = [f'b{i}' for i in range(8)]
    e, _ = fields(names, 8, 1)
    m = (e * 0x0102040810204080) >> 56
    return [('m = (e * 0x0102040810204080) >> 56', m)], [('mask', m, {f'b{i}': 1 << i for i in range(8)})], \
        'every byte 0 or 1'


def smear255():
    """Day 4's '?' -> 0 step: (zero_bytes(..) >> 7) * 0xff turns each 0/1 byte into 0x00/0xff, no carry."""
    names = [f'b{i}' for i in range(8)]
    e, _ = fields(names, 8, 1)
    m = e * 0xFF
    return [('m = e * 0xff', m)], [(f'byte{i}', m.field(8 * i, 8 * i + 8), {f'b{i}': 255}) for i in range(8)], \
        'every byte 0 or 1'


def day5_oct():
    """Day 5's [oct] button in a 16-bit lane, for v < 4096 (four octal digits d0..d3, d0 lowest):
    v + 2 d1 + 36 d2 + 488 d3 with d_k = (v >> 3k) & 7, as in day05_fast.c."""
    names = ['d0', 'd1', 'd2', 'd3']
    v, _ = fields(names, 3, 7, w=16)
    d1, d2, d3 = mask(v >> 3, 7, 'd1'), mask(v >> 6, 7, 'd2'), mask(v >> 9, 7, 'd3')
    r = v + d1 * 2 + d2 * 36 + d3 * 488
    return [('d_k = (v >> 3k) & 7', d3), ('r = v + 2 d1 + 36 d2 + 488 d3', r)], \
        [('value', r, {'d0': 1, 'd1': 10, 'd2': 100, 'd3': 1000})], 'v < 4096'


def day5_oct_short():
    """The same without the masks: v + 2 (v >> 3) + 20 (v >> 6) + 200 (v >> 9). The shifted values are
    u_k = v >> 3k = sum over j >= k of 8^(j-k) d_j, and 2 u1 + 20 u2 + 200 u3 = 2 d1 + 36 d2 + 488 d3, so the
    three ANDs are dead. Horner: v + 2 (u1 + 10 (u2 + 10 u3))."""
    names = ['d0', 'd1', 'd2', 'd3']
    v, _ = fields(names, 3, 7, w=16)
    r = v + (v >> 3) * 2 + (v >> 6) * 20 + (v >> 9) * 200
    return [('r = v + 2 (v >> 3) + 20 (v >> 6) + 200 (v >> 9)', r)], \
        [('value', r, {'d0': 1, 'd1': 10, 'd2': 100, 'd3': 1000})], 'v < 4096'


def day5_oct_horner():
    """The form to emit on x86 (3 shifts, 2 multiplies, 4 adds; was 3 shifts, 2 ANDs, 2 multiplies, 3 adds):
    t = (v >> 3) + 10 ((v >> 6) + 10 (v >> 9)); r = v + t + t."""
    names = ['d0', 'd1', 'd2', 'd3']
    v, _ = fields(names, 3, 7, w=16)
    t = (v >> 3) + ((v >> 6) + (v >> 9) * 10) * 10
    r = v + t + t
    return [('t = (v >> 3) + 10 ((v >> 6) + 10 (v >> 9))', t), ('r = v + t + t', r)], \
        [('value', r, {'d0': 1, 'd1': 10, 'd2': 100, 'd3': 1000})], 'v < 4096'


def positions(base_max):
    """Day 4 split_pos and Day 6 token_ends: four 16-bit byte offsets t_k <= 7 from a table, plus the word's
    position times 0x0001000100010001. Exact while base + 7 fits 16 bits."""
    names = ['t0', 't1', 't2', 't3', 'base']
    x, _ = fields(names[:4], 16, 7)
    x.b['base'] = base_max
    pos = x + Form({'base': 0x0001000100010001}, x.b)
    out = [(f'pos{k}', pos.field(16 * k, 16 * k + 16), {f't{k}': 1, 'base': 1}) for k in range(4)]
    return [('PT[m] + base * 0x0001000100010001', pos)], out, f'base <= {base_max}'


def positions_limit():
    """The largest base for which `positions` proves: the precondition, found by bisection."""
    lo, hi = 0, 1 << 20
    while lo < hi:
        mid = (lo + hi + 1) // 2
        try:
            positions(mid)
            lo = mid
        except Unprovable:
            hi = mid - 1
    return lo


# ---------------------------------------------------------------- lane lemmas, checked on every lane value

def _term(x, term, L):
    """One lane of a term, with no carry in: (value mod 2^L, whether it carries or borrows out)."""
    kind = term[0]
    if kind == 'add':                      # (x & m) + c
        _, m, c = term
        r = (x & m) + c
        return r % (1 << L), r >> L != 0
    if kind == 'sub':
        r = x - term[1]
        return r % (1 << L), r < 0
    if kind == 'id':
        return x, False
    if kind == 'const':
        return term[1], False
    if kind == 'xor':
        return x ^ term[1], False
    raise ValueError(kind)


def lane_exact(L, terms, flag, pred, pre=None, negate=False, only_flag=True):
    """Lemma: if no term carries or borrows out of a lane for any lane value, the word computation is the
    lane computation in every lane at once. Checks that, and that bit `flag` of the lane result is pred(x),
    for every x in 0..2^L-1 (`pre` first maps x, e.g. an xor). Returns (ok, message)."""
    for x0 in range(1 << L):
        x = pre(x0) if pre else x0
        r = 0
        for t in terms:
            v, out = _term(x, t, L)
            if out:
                return False, f'lane value {x0:#x}: term {t} carries out of the lane'
            r |= v
        if negate:
            r ^= (1 << L) - 1
        if bool(r >> flag & 1) != bool(pred(x0)):
            return False, f'lane value {x0:#x}: flag {r >> flag & 1}, expected {int(bool(pred(x0)))}'
        if not only_flag and r & ~(1 << flag):
            return False, f'lane value {x0:#x}: bits other than the flag are set ({r:#x}); the caller needs them 0'
    return True, f'all {1 << L} lane values: no carry leaves a lane, and the flag is exact'


def lane_validator(L, lanes, flag):
    """Lemma (lowest bad lane): the word's OR of terms has no flag bit set iff every lane is valid, provided
    (1) a valid lane never carries or borrows out of any term and leaves its flag clear, and (2) an invalid
    lane sets its flag on its own (with no carry in). Proof: if every lane is valid, no carry moves, so each
    lane is its local value and every flag is clear; otherwise the lowest invalid lane gets no carry from
    the valid lanes below it, so its flag is set. `lanes` lists (terms, valid set) from lane 0 up.
    Checks (1) and (2) on all 2^L values of every lane."""
    for k, (terms, valid) in enumerate(lanes):
        for x in range(1 << L):
            r, out = 0, False
            for t in terms:
                v, o = _term(x, t, L)
                r |= v
                out |= o
            f = bool(r >> flag & 1)
            if x in valid and (out or f):
                return False, f'lane {k}, valid value {x:#x}: ' + ('a carry leaves the lane' if out else 'flag set')
            if x not in valid and not f:
                return False, f'lane {k}, invalid value {x:#x} is not flagged'
    return True, f'{len(lanes)} lanes x {1 << L} values: flags exactly the words with an invalid lane'


def day1_valid():
    """Day 1 SWAR_BAD: (X + 0x7546464675464646) | (X - 0x0A3030300A303030) | X, bit 7 of every byte."""
    dig = ([('add', 0xFF, 0x46), ('sub', 0x30), ('id',)], set(range(0x30, 0x3A)))
    nl = ([('add', 0xFF, 0x75), ('sub', 0x0A), ('id',)], {0x0A})
    return lane_validator(8, [dig, dig, dig, nl, dig, dig, dig, nl], 7)


def day1_valid_short():
    """SWAR_BAD without its `| X`: (X + 0x7546464675464646) | (X - 0x0A3030300A303030). A byte with bit 7
    set already sets bit 7 of the sum or of the difference (checked on all 256 values of both lane kinds),
    so the third term never adds a flag. One OR fewer per 8 bytes."""
    dig = ([('add', 0xFF, 0x46), ('sub', 0x30)], set(range(0x30, 0x3A)))
    nl = ([('add', 0xFF, 0x75), ('sub', 0x0A)], {0x0A})
    return lane_validator(8, [dig, dig, dig, nl, dig, dig, dig, nl], 7)


DAY4_ZB_TERMS = [('add', 0x7F, 0x7F), ('id',), ('const', 0x7F)]


def day4_zero_bytes():
    """Day 4 zero_bytes: ~(((v & LOW7) + LOW7) | v | LOW7), bit 7 of each byte, is exactly 'the byte is 0'."""
    return lane_exact(8, DAY4_ZB_TERMS, 7, lambda x: x == 0, negate=True, only_flag=False)


DAY6_DEGW_TERMS = [('add', 0x7FFF, 0x7FFF), ('id',)]


def day6_degw():
    """Day 6 degw: f = W ^ ~0; ((f & 0x7fff..) + 0x7fff..) | f, bit 15 of each 16-bit field, is exactly
    'the field of W is not 0xffff' (an empty slot)."""
    return lane_exact(16, DAY6_DEGW_TERMS, 15, lambda x: x != 0xFFFF, pre=lambda x: x ^ 0xFFFF)


# ---------------------------------------------------------------- whole functions, on the input's alphabet

def _token_value(w):
    """day06_fast.c token_value, transcribed (32-bit unsigned arithmetic)."""
    M = 0xFFFFFFFF
    nd = ~w & 0x10101010 & M
    x = ((nd << 1) | 1) & ((1 << 64) - 1)
    lz = (64 - x.bit_length()) - 31
    keep = (M << ((((31 - lz) | 7) + 1))) & M if ((31 - lz) | 7) + 1 < 32 else 0
    v = (w ^ 0x30303030) & keep
    v = ((v * 10 + (v >> 8)) & M) & 0x00FF00FF
    return ((v * 0x640001) & M) >> 16 & 0xFFFF


def _window_value(w):
    """day06_fast.c window_value, transcribed."""
    M = 0xFFFFFFFF
    x = ~w & 0x10101010 & M
    x |= x >> 8
    x |= x >> 16
    y = x >> 4
    clear = ((y << 8) - y) & M
    v = (w ^ 0x30303030) & ~clear & M
    v = ((v * 10 + (v >> 8)) & M) & 0x00FF00FF
    return ((v * 0x640001) & M) >> 16 & 0xFFFF


def day6_token_classes(alphabet=b'\n,-0123456789'):
    """Every 4-byte window ending in a token's last digit, over the input's alphabet: 1-4 digits, a
    non-digit before them, anything before that. Checks token_value and window_value against the decimal
    value, and the class test they rest on (bit 4 set exactly on the digits)."""
    digits = b'0123456789'
    others = bytes(c for c in alphabet if c not in digits)
    bad = [chr(c) for c in alphabet if bool(c & 0x10) != (c in digits)]
    if bad:
        return False, f'bit 4 does not separate digits on this alphabet: {bad!r}'
    import itertools
    n = 0
    for k in range(1, 5):
        for ds in itertools.product(digits, repeat=k):
            pres = [()] if k == 4 else [(o,) + rest for o in others
                                        for rest in itertools.product(alphabet, repeat=3 - k)]
            for pre in pres:
                bs = bytes(pre[::-1]) + bytes(ds)
                w = int.from_bytes(bs, 'little')
                want = int(bytes(ds))
                for f in (_token_value, _window_value):
                    if f(w) != want:
                        return False, f'{f.__name__[1:]} on {bs!r}: {f(w)}, expected {want}'
                n += 1
    return True, f'{n} windows over the alphabet {alphabet!r}: both functions give the decimal value'


FORMS = {'day7-digits8': None, 'lemire-digits8': None, 'day1-ids': day1_ids, 'day6-token': day6_token,
         'day6-token-avx512': day6_token_avx512, 'gather8': gather8, 'smear255': smear255,
         'day5-oct': day5_oct, 'day5-oct-short': day5_oct_short,
         'day5-oct-horner': day5_oct_horner,
         'positions': lambda: positions(65528)}
LANES = {'day1-valid': day1_valid, 'day1-valid-short': day1_valid_short, 'day4-zero-bytes': day4_zero_bytes, 'day6-degw': day6_degw,
         'day6-token-classes': day6_token_classes}
EXAMPLES = {'day7-digits8': day7_digits8, 'lemire-digits8': day7_digits8_lemire}

# Lane programs whose flag claim is also a Lean theorem about the C expression on every 64-bit word: lane_exact proved
# for every lane width and lane count (lean/Santa/Lanes.lean), the one-lane facts by the kernel (Santa/LanesSwar.lean)
MECHANIZED = {
    'day4-zero-bytes': ('Santa.Lanes.day4_zero_bytes', 'bit 8i+7 of zero_bytes(v) is set iff byte i of v is 0; '
                        'that the other bits are clear is the lane check here, not the theorem'),
    'day6-degw': ('Santa.Lanes.day6_degw', 'bit 16i+15 of degw\'s t is set iff field i of W is not 0xffff'),
}


# ---------------------------------------------------------------- the pruner: which masks and terms are dead?

TAGS = {'day7-digits8': ['a', 'b'], 'lemire-digits8': ['m1', 'm2', 'm3'], 'day1-ids': ['pairs', 'id0', 'id1'],
        'day6-token': ['pairs', 'out'], 'day5-oct': ['d1', 'd2', 'd3']}


SMT_LOG = []       # (example, masks off, z3 verdict) for the subsets the bounds left undecided


def _lane_validator_terms(lanes_terms, valids, drop):
    lanes = [([t for i, t in enumerate(ts) if i not in drop], v) for ts, v in zip(lanes_terms, valids)]
    return lane_validator(8, lanes, 7)


def prune(name, smt=False):
    """Try every subset of the example's masks (or OR terms) switched off; return the largest subsets that
    still prove, with every proof re-run in full. A search, so its claim is: within this program's own
    masks and terms, nothing more can go *for the value on the precondition*. A mask can still matter
    outside the precondition: Day 1's `& 1023` on the second ID is value-dead on valid words but keeps the
    table index in bounds on invalid ones (`swar_ids_lt`), so check removals against safety theorems too."""
    import itertools
    results = []
    if name in TAGS:
        tags = TAGS[name]
        for r in range(1, len(tags) + 1):
            for sub in itertools.combinations(tags, r):
                _OFF.clear()
                _OFF.update(sub)
                undecided = False
                try:
                    ok = prove_form(name)[3]
                except Unprovable:
                    ok, undecided = False, True
                finally:
                    _OFF.clear()
                if ok:
                    results.append(sub)
                elif undecided and smt:
                    # bounds cannot say; decide at full width (P3)
                    v, _ = smt_prove(name, sub)
                    if v == 'proved':
                        results.append(sub + ('(proved by z3 at full width)',))
                    SMT_LOG.append((name, sub, v))
        return tags, results
    if name in ('day1-valid', 'day4-zero-bytes', 'day6-degw'):
        if name == 'day1-valid':
            dig = [('add', 0xFF, 0x46), ('sub', 0x30), ('id',)]
            nl = [('add', 0xFF, 0x75), ('sub', 0x0A), ('id',)]
            names = ['+A', '-B', 'X']
            run = lambda drop: _lane_validator_terms([dig, dig, dig, nl, dig, dig, dig, nl],
                                                     [set(range(0x30, 0x3A))] * 3 + [{0x0A}] + [set(range(0x30, 0x3A))] * 3 + [{0x0A}], drop)
        elif name == 'day4-zero-bytes':
            names = ['(v&LOW7)+LOW7', 'v', 'LOW7']
            run = lambda drop: lane_exact(8, [t for i, t in enumerate(DAY4_ZB_TERMS) if i not in drop], 7,
                                          lambda x: x == 0, negate=True, only_flag=False)
        else:
            names = ['(f&0x7fff)+0x7fff', 'f']
            run = lambda drop: lane_exact(16, [t for i, t in enumerate(DAY6_DEGW_TERMS) if i not in drop], 15,
                                          lambda x: x != 0xFFFF, pre=lambda x: x ^ 0xFFFF)
        for r in range(1, len(names)):
            for sub in itertools.combinations(range(len(names)), r):
                if run(set(sub))[0]:
                    results.append(tuple(names[i] for i in sub))
        return names, results
    return [], []


def solve_combo(forms, want):
    """Integer coefficients k_i with sum k_i forms_i == want exactly (as linear forms), or None. Exact
    rational elimination; then the combination is rebuilt as a Form, so the bounds are re-proved."""
    from fractions import Fraction
    vars_ = sorted(set(want) | {v for f in forms for v in f.t})
    n = len(forms)
    rows = [[Fraction(f.t.get(v, 0)) for f in forms] + [Fraction(want.get(v, 0))] for v in vars_]
    piv, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if pr is None:
            continue
        rows[r], rows[pr] = rows[pr], rows[r]
        rows[r] = [x / rows[r][c] for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                rows[i] = [a - rows[i][c] * b for a, b in zip(rows[i], rows[r])]
        piv.append(c)
        r += 1
    if any(all(x == 0 for x in row[:n]) and row[n] != 0 for row in rows):
        return None
    k = [Fraction(0)] * n
    for i, c in enumerate(piv):
        k[c] = rows[i][n]
    if any(x.denominator != 1 for x in k):
        return None
    k = [int(x) for x in k]
    out = Form({}, forms[0].b, w=forms[0].w)
    for ki, f in zip(k, forms):
        if ki:
            out = out + f * ki
    return k if out.t == want else None


def resolve_oct():
    """Day 5 [oct] with every mask switched off: find k with v + k1 (v>>3) + k2 (v>>6) + k3 (v>>9) = the
    decimal reading. A search over the program's own shape, with the masks gone and the constants re-solved."""
    v, _ = fields(['d0', 'd1', 'd2', 'd3'], 3, 7, w=16)
    return solve_combo([v, v >> 3, v >> 6, v >> 9], {'d0': 1, 'd1': 10, 'd2': 100, 'd3': 1000})


def prove(name):
    steps, r, want = EXAMPLES[name]()
    ok = r.t == want
    return steps, r, want, ok


def prove_form(name):
    """Every example as (steps, [(label, form, want)], precondition) -> (steps, results, pre, ok)."""
    if name in EXAMPLES:
        steps, r, want = EXAMPLES[name]()
        return steps, [('result', r, want)], 'every digit d_i in 0..9 (one per byte, d0 lowest)', r.t == want
    steps, results, pre = FORMS[name]()
    return steps, results, pre, all(f.t == want for _, f, want in results)


def main(argv=None):
    p = argparse.ArgumentParser(prog='santa swar', description=__doc__.split('\n\n')[0])
    p.add_argument('example', choices=sorted(set(EXAMPLES) | set(FORMS) | set(LANES) | {'positions-limit', 'all'}))
    p.add_argument('--prune', action='store_true', help='search for masks and OR terms that can be removed')
    p.add_argument('--prove', action='store_true', help='decide with z3 at full width (QF_BV) what the bounds leave '
                   'undecided: with --prune, the mask subsets the bounds cannot prove; else also confirm each example')
    a = p.parse_args(argv)
    if a.example == 'day5-oct' and a.prune:
        print(f'day5-oct, all masks off, constants re-solved: v*{{}} + (v>>3)*{{}} + (v>>6)*{{}} + (v>>9)*{{}}'
              .format(*resolve_oct()))
    if a.prune:
        names = sorted(set(TAGS) | {'day1-valid', 'day4-zero-bytes', 'day6-degw'}) if a.example == 'all' else [a.example]
        for name in names:
            SMT_LOG.clear()
            parts, removable = prune(name, smt=a.prove)
            for _, sub, v in SMT_LOG:
                print(f'  {name}: bounds undecided with {set(sub)} off; z3 at full width: {v}')
            if not parts:
                print(f'{name}: nothing to prune')
                continue
            best = max(removable, key=len) if removable else ()
            print(f'{name}: {len(parts)} masks/terms {parts}; removable: ' +
                  (', '.join('{' + ', '.join(r) + '}' for r in removable) if removable else 'none') +
                  (f'; at most {len(best)} at once: {set(best)}' if best else ''))
        return 0
    names = sorted(set(EXAMPLES) | set(FORMS) | set(LANES)) if a.example == 'all' else [a.example]
    if a.example == 'positions-limit':
        b = positions_limit()
        print(f'positions: exact for every base <= {b} (base + 7 must fit 16 bits)')
        return 0
    bad = 0
    for name in names:
        if name in LANES:
            ok, msg = LANES[name]()
            print(f'{name}: {"proved" if ok else "FAILS"}: {msg}')
            if ok and name in MECHANIZED:
                thm, what = MECHANIZED[name]
                print(f'  evidence: mechanized for every 64-bit word: {thm} (lean/Santa/LanesSwar.lean): {what}')
            bad += not ok
            continue
        try:
            steps, results, pre, ok = prove_form(name)
        except Unprovable as e:
            if a.prove:
                v, x = smt_prove(name)
                print(f'{name}: not provable by bounds ({e}); z3 at full width: {v}' + (f' {x}' if x else ''))
                bad += v != 'proved'
            else:
                print(f'{name}: not provable by bounds: {e}')
                bad += 1
            continue
        if a.prove:
            v, x = smt_prove(name)
            if v != 'unsupported':
                print(f'{name}: z3 at full width: {v}' + (f' {x}' if x else ''))
        print(f'{name}: precondition {pre}')
        if a.example != 'all':
            for text, f in steps:
                print(f'  {text}\n      = {f.show()}   (largest {f.max():#x})')
        for label, f, want in results:
            print(f'  {label} = {f.show()}' + ('' if f.t == want else '   NOT the expected ' + str(want)))
        print('  proved for every input meeting the precondition' if ok else '  FAILS')
        bad += not ok
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
