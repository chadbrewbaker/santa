"""AI-assisted (Claude), human review required.

santa tnum: known-bits (tristate number) arithmetic, and the lowest-bad-lane check without listing lanes.

A tnum (v, m) over w bits stands for every x with x & ~m == v: bits in m are unknown, the rest are known and
equal to v's (v & m == 0). This is the abstract domain of the Linux eBPF verifier; the add and subtract
below are its transfer functions, proved sound and optimal by Vishwanathan, Shachnai, Narayana and
Nagarakatte ("Sound, Precise, and Fast Abstract Interpretation with Tristate Numbers", CGO 2022). Anneal
(google/anneal) uses the same domain for its bitwise and carry-propagation checks.

What SANTA uses it for: Theorem 15.13 (the lowest bad lane) needs, for every value of a lane, whether a term
carries out of the lane and what the flag bit is. `swar.lane_validator` lists all 2^L values, which is fine
for bytes and impossible for 32-bit lanes. `lane_validator` here evaluates the terms on a whole block of
lane values at once (a tnum), at width L + 1 so that the carry or borrow out is bit L of the result, and
splits a block on its highest unknown bit only when the answer is not yet known. A block of one value is a
plain evaluation, so the check is complete: it gives the same verdict as listing, usually after a few
dozen evaluations instead of 2^L.

    santa tnum day1                     # Day 1's format check, both versions, against the enumeration
    santa tnum range --lanes 32 --lo 0x30 --hi 0x39     # a digit check in 32-bit lanes (UTF-32)
    santa tnum bench                    # evaluations and time, tnum against listing, L = 8, 16, 32

Evidence: the transfer functions are tested exhaustively for soundness (and add, sub, and, or, xor for
optimality) at width 4 by tests/test_tnum.py; their soundness at every width is the paper's (proved with an
SMT solver). `santa tnum prove` proves soundness of add, sub, and, or, xor, shifts by any amount and not at
64 bits with z3, running these same methods on bit-vectors (proved (SMT)); multiplication and optimality stay
exhaustive at small widths. The lane check reduces to them.
"""
import argparse
import sys
import time


class Tnum:
    __slots__ = ('v', 'm', 'w')

    def __init__(self, v, m, w=64):
        full = (1 << w) - 1
        m &= full
        self.v, self.m, self.w = v & full & ~m, m, w

    # ---- construction and queries
    @classmethod
    def const(cls, x, w=64):
        return cls(x, 0, w)

    @classmethod
    def unknown(cls, w=64):
        return cls(0, (1 << w) - 1, w)

    @classmethod
    def from_range(cls, lo, hi, w=64):
        """The smallest tnum holding every value in [lo, hi]: the common high bits are known."""
        d = lo ^ hi
        if d == 0:
            return cls(lo, 0, w)
        m = (1 << d.bit_length()) - 1
        return cls(lo & ~m, m, w)

    def __contains__(self, x):
        return (x & ~self.m & ((1 << self.w) - 1)) == self.v and 0 <= x < (1 << self.w)

    def __eq__(self, o):
        return (self.v, self.m, self.w) == (o.v, o.m, o.w)

    def __hash__(self):
        return hash((self.v, self.m, self.w))

    def __repr__(self):
        s = ''.join('x' if self.m >> i & 1 else str(self.v >> i & 1) for i in reversed(range(self.w)))
        return f'Tnum({s})'

    def members(self):
        """Every value (2^popcount(m) of them; callers keep m small)."""
        bits = [i for i in range(self.w) if self.m >> i & 1]
        for k in range(1 << len(bits)):
            x = self.v
            for j, b in enumerate(bits):
                if k >> j & 1:
                    x |= 1 << b
            yield x

    def size(self):
        return 1 << bin(self.m).count('1')

    def bit(self, i):
        """0, 1, or None for unknown."""
        if self.m >> i & 1:
            return None
        return self.v >> i & 1

    def split(self):
        """Two halves on the highest unknown bit."""
        b = self.m.bit_length() - 1
        m = self.m & ~(1 << b)
        return Tnum(self.v, m, self.w), Tnum(self.v | 1 << b, m, self.w)

    def resize(self, w):
        return Tnum(self.v, self.m, w)

    def join(self, o):
        """Smallest tnum holding both."""
        m = self.m | o.m | (self.v ^ o.v)
        return Tnum(self.v, m, self.w)

    # ---- transfer functions (all mod 2^w)
    def _full(self):
        return (1 << self.w) - 1

    def __add__(self, o):
        f = self._full()
        sm = (self.m + o.m) & f
        sv = (self.v + o.v) & f
        sigma = (sm + sv) & f
        chi = sigma ^ sv
        mu = chi | self.m | o.m
        return Tnum(sv & ~mu, mu, self.w)

    def __sub__(self, o):
        f = self._full()
        dv = (self.v - o.v) & f
        alpha = (dv + self.m) & f
        beta = (dv - o.m) & f
        chi = alpha ^ beta
        mu = chi | self.m | o.m
        return Tnum(dv & ~mu, mu, self.w)

    def __and__(self, o):
        alpha = self.v | self.m
        beta = o.v | o.m
        v = self.v & o.v
        return Tnum(v, alpha & beta & ~v, self.w)

    def __or__(self, o):
        v = self.v | o.v
        return Tnum(v, (self.m | o.m) & ~v, self.w)

    def __xor__(self, o):
        v = self.v ^ o.v
        mu = self.m | o.m
        return Tnum(v & ~mu, mu, self.w)

    def __lshift__(self, k):
        return Tnum(self.v << k, self.m << k, self.w)

    def __rshift__(self, k):
        return Tnum(self.v >> k, self.m >> k, self.w)

    def __mul__(self, o):
        """The kernel's tnum_mul (sound, not optimal)."""
        acc_v = (self.v * o.v) & self._full()
        acc_m = Tnum(0, 0, self.w)
        a, b = self, o
        while a.v or a.m:
            if a.v & 1:
                acc_m = acc_m + Tnum(0, b.m, self.w)
            elif a.m & 1:
                acc_m = acc_m + Tnum(0, b.v | b.m, self.w)
            a, b = a >> 1, b << 1
        return Tnum(acc_v, 0, self.w) + acc_m

    def __invert__(self):
        return Tnum(~self.v & ~self.m, self.m, self.w)


class UBV:
    """an unsigned z3 bit-vector with Python's operators (>> logical, as on non-negative ints), so the transfer
    functions above run unchanged on symbolic values"""
    __slots__ = ('t',)

    def __init__(self, t):
        self.t = t

    @staticmethod
    def _u(o):
        return o.t if isinstance(o, UBV) else o

    def __and__(self, o):
        return UBV(self.t & self._u(o))

    __rand__ = __and__

    def __or__(self, o):
        return UBV(self.t | self._u(o))

    __ror__ = __or__

    def __xor__(self, o):
        return UBV(self.t ^ self._u(o))

    __rxor__ = __xor__

    def __add__(self, o):
        return UBV(self.t + self._u(o))

    __radd__ = __add__

    def __sub__(self, o):
        return UBV(self.t - self._u(o))

    def __rsub__(self, o):
        return UBV(self._u(o) - self.t)

    def __invert__(self):
        return UBV(~self.t)

    def __lshift__(self, k):
        return UBV(self.t << self._u(k))

    def __rshift__(self, k):
        import z3
        return UBV(z3.LShR(self.t, self._u(k)))


def smt_soundness(w=64, timeout_ms=120000):
    """Soundness of the transfer functions at width w, by z3 (QF_BV): for all tnums (v & m = 0) and all members
    x, y, the concrete result is a member of the abstract one. [(operation, verdict)], verdict 'proved' (unsat),
    'counterexample' or 'timeout'. Multiplication is not covered (its loop depends on the values)."""
    import z3
    names = 'v1 m1 v2 m2 x y k'.split()
    V1, M1, V2, M2, X, Y, K = (z3.BitVec(n, w) for n in names)
    a, b = Tnum(UBV(V1), UBV(M1), w), Tnum(UBV(V2), UBV(M2), w)
    pre = [V1 & M1 == 0, V2 & M2 == 0, X & ~M1 == V1, Y & ~M2 == V2, z3.ULT(K, w)]
    ops = [('add', lambda s, o: s + o, lambda x, y: x + y), ('sub', lambda s, o: s - o, lambda x, y: x - y),
           ('and', lambda s, o: s & o, lambda x, y: x & y), ('or', lambda s, o: s | o, lambda x, y: x | y),
           ('xor', lambda s, o: s ^ o, lambda x, y: x ^ y),
           ('shl by k', lambda s, o: s << UBV(K), lambda x, y: x << K),
           ('shr by k', lambda s, o: s >> UBV(K), lambda x, y: z3.LShR(x, K)),
           ('not', lambda s, o: ~s, lambda x, y: ~x)]
    out = []
    for name, abst, conc in ops:
        r = abst(a, b)
        z = conc(X, Y)
        sv = z3.Solver()
        sv.set('timeout', timeout_ms)
        sv.add(*pre)
        sv.add(z3.Or((z & ~r.m.t) != r.v.t, (r.v.t & r.m.t) != 0))
        res = sv.check()
        out.append((name, 'proved' if res == z3.unsat else 'counterexample' if res == z3.sat else 'timeout'))
    return out


def blocks(lo, hi, w):
    """[lo, hi] as disjoint aligned tnums (the prefix cover: at most 2w of them)."""
    out = []
    while lo <= hi:
        size = lo & -lo if lo else 1 << w
        while size > hi - lo + 1:
            size >>= 1
        out.append(Tnum(lo, size - 1, w))
        lo += size
    return out


def intervals_of(values):
    """A finite set of integers as sorted maximal intervals."""
    xs = sorted(values)
    out = []
    for x in xs:
        if out and out[-1][1] == x - 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return [tuple(p) for p in out]


def complement(ivs, L):
    out, at = [], 0
    for lo, hi in sorted(ivs):
        if lo > at:
            out.append((at, lo - 1))
        at = max(at, hi + 1)
    if at < 1 << L:
        out.append((at, (1 << L) - 1))
    return out


# ---------------------------------------------------------------- one lane of a SWAR term, abstractly

def term_tnum(x, term, L):
    """One lane of a term with no carry in, on a block x of L-bit lane values. Returns (result's low L bits,
    the carry or borrow out as 0/1/None). Same term language as swar._term."""
    W = L + 1
    xx = x.resize(W)
    kind = term[0]
    if kind == 'add':                      # (x & m) + c
        _, m, c = term
        r = (xx & Tnum.const(m & ((1 << L) - 1), W)) + Tnum.const(c, W)
    elif kind == 'sub':
        r = xx - Tnum.const(term[1], W)
    elif kind == 'id':
        r = xx
    elif kind == 'const':
        r = Tnum.const(term[1], W)
    elif kind == 'xor':
        r = xx ^ Tnum.const(term[1], W)
    else:
        raise ValueError(kind)
    return r.resize(L), r.bit(L)


def lane_validator(L, lanes, flag, limit=None):
    """Theorem 15.13's two conditions, checked on blocks of lane values. `lanes` lists (terms, valid) from
    lane 0 up, where valid is a set of values or a list of (lo, hi) intervals. Returns (ok, message, evals)."""
    evals = 0
    for k, (terms, valid) in enumerate(lanes):
        ivs = intervals_of(valid) if isinstance(valid, (set, frozenset)) else list(valid)
        jobs = [(b, True) for lo, hi in ivs for b in blocks(lo, hi, L)]
        jobs += [(b, False) for lo, hi in complement(ivs, L) for b in blocks(lo, hi, L)]
        while jobs:
            x, is_valid = jobs.pop()
            evals += 1
            if limit and evals > limit:
                return None, f'gave up after {limit} evaluations', evals
            r, carry = Tnum(0, 0, L), 0
            for t in terms:
                v, o = term_tnum(x, t, L)
                r = r | v
                carry = 1 if o == 1 or carry == 1 else (None if o is None or carry is None else 0)
            f = r.bit(flag)
            if is_valid:
                if carry == 0 and f == 0:
                    continue
                if x.m == 0:
                    why = 'a carry leaves the lane' if carry else 'flag set'
                    return False, f'lane {k}, valid value {x.v:#x}: {why}', evals
            else:
                if f == 1:
                    continue
                if x.m == 0:
                    return False, f'lane {k}, invalid value {x.v:#x} is not flagged', evals
            jobs.extend((h, is_valid) for h in x.split())
    return True, f'{len(lanes)} lanes x 2^{L} values: flags exactly the words with an invalid lane', evals


# ---------------------------------------------------------------- presets

def day1_lanes(short):
    dig_t = [('add', 0xFF, 0x46), ('sub', 0x30)] + ([] if short else [('id',)])
    nl_t = [('add', 0xFF, 0x75), ('sub', 0x0A)] + ([] if short else [('id',)])
    dig = (dig_t, [(0x30, 0x39)])
    nl = (nl_t, [(0x0A, 0x0A)])
    return [dig, dig, dig, nl, dig, dig, dig, nl]


def range_lanes(L, lo, hi, nlanes=1, with_id=False):
    """A lane-wise range check lo <= x <= hi (hi < 2^(L-1)): (x + (2^(L-1) - 1 - hi)) | (x - lo), top bit."""
    assert 0 <= lo <= hi < 1 << (L - 1)
    terms = [('add', (1 << L) - 1, (1 << (L - 1)) - 1 - hi), ('sub', lo)] + ([('id',)] if with_id else [])
    return [(terms, [(lo, hi)])] * nlanes


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa tnum', description=__doc__.split('\n\n')[1])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('day1')
    r = sub.add_parser('range')
    r.add_argument('--lanes', type=int, default=32, help='lane width L')
    r.add_argument('--lo', type=lambda s: int(s, 0), default=0x30)
    r.add_argument('--hi', type=lambda s: int(s, 0), default=0x39)
    sub.add_parser('bench')
    pv = sub.add_parser('prove', help='soundness of the transfer functions at full width, with z3')
    pv.add_argument('--width', type=int, default=64)
    pv.add_argument('--timeout', type=float, default=120)
    a = ap.parse_args(argv)
    if a.cmd == 'prove':
        res = smt_soundness(a.width, int(a.timeout * 1000))
        for name, v in res:
            print(f'{name:9} {v}')
        print(f'(soundness for all tnums and members at {a.width} bits; mul and optimality: exhaustive at small widths)')
        return 0 if all(v == 'proved' for _, v in res) else 1
    if a.cmd == 'day1':
        from . import swar
        for short in (False, True):
            name = 'without | X' if short else 'with | X'
            t0 = time.perf_counter()
            ok, msg, n = lane_validator(8, day1_lanes(short), 7)
            t1 = time.perf_counter()
            ok2, _ = (swar.day1_valid_short if short else swar.day1_valid)()
            t2 = time.perf_counter()
            print(f'Day 1 {name}: {"OK" if ok else "FAIL"} ({msg}); {n} block evaluations in {1e3 * (t1 - t0):.1f} ms;'
                  f' listing agrees: {ok == ok2} ({1e3 * (t2 - t1):.1f} ms)')
        return 0
    if a.cmd == 'range':
        t0 = time.perf_counter()
        ok, msg, n = lane_validator(a.lanes, range_lanes(a.lanes, a.lo, a.hi), a.lanes - 1)
        print(f'{"OK" if ok else "FAIL"}: {msg}; {n} block evaluations, {1e3 * (time.perf_counter() - t0):.1f} ms')
        return 0 if ok else 1
    if a.cmd == 'bench':
        return bench()
    return 2


def bench():
    from . import swar
    print('lane check, tnum blocks vs listing every lane value (Python, one core)')
    print(f'{"L":>3} {"check":<22} {"tnum evals":>10} {"tnum ms":>9} {"listing evals":>14} {"listing ms":>11}')
    for L in (8, 16, 32):
        lanes = range_lanes(L, 0x30, 0x39)
        t0 = time.perf_counter()
        ok, _, n = lane_validator(L, lanes, L - 1)
        t1 = time.perf_counter()
        if L <= 16:
            sets = [(t, set(range(0x30, 0x3A))) for t, _ in lanes]
            ok2, _ = swar.lane_validator(L, sets, L - 1)
            t2 = time.perf_counter()
            assert ok == ok2
            lst = f'{1 << L:>14} {1e3 * (t2 - t1):>11.1f}'
        else:
            lst = f'{1 << L:>14} {"(not run)":>11}'
        print(f'{L:>3} {"digit range, 1 lane":<22} {n:>10} {1e3 * (t1 - t0):>9.2f} {lst}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
