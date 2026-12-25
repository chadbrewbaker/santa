"""AI-assisted (Claude), human review required.

santa fpcert: prove a floating-point formula exact on a whole range by rounding-error rules, without listing.

`santa fpexact` proves Door 8's step formula floor((sqrt(8q + 1) + 1) / 2) exact by checking both ends of all
67 million steps below 2^51. This module proves the same kind of claim from a handful of facts about binary
floating point with p-bit significands (p = 53 for double), one check per binade instead of one per step:

  R1 (exact integers)   an integer N with |N| <= 2^p is a float; conversion of a larger one errs by at most
                        half the spacing of its binade, 2^(E - p) for 2^E <= N < 2^(E+1).
  R2 (Sterbenz)         if y/2 <= x <= 2y, then x - y is a float: subtraction of close values is exact.
  R3 (power-of-two)     multiplying by 2^k is exact (no overflow or underflow in the ranges used here).
  R4 (sqrt gap)         let t be a positive float and s = fl(sqrt(M)) with M a float.
                          below: if M >= t^2 - d, d >= 0, and d / (2t - d/t) < sp-(t) / 2, then s >= t;
                          above: if M <= t^2 - h, h > 0, and h / t >= sp-(t), then s < t,
                        where sp-(t) is the spacing of floats just below t (2^(e+1-p) for 2^e < t < 2^(e+1),
                        2^(e-p) at t = 2^e). Proof: t - sqrt(t^2 - d) = d / (t + sqrt(t^2 - d)), and
                        sqrt(t^2 - d) >= t - d/t; and sqrt(t^2 - h) < t - h/(2t);
                        a correctly rounded result crosses t only if the exact value is within sp-(t)/2 of
                        it, and ties at the midpoint are excluded by the strict inequalities.
  R5 (halving a step)   if m is an odd integer, m + 2 < 2^p, and s is a float in [m, m + 2), then
                        floor(fl(fl(s + 1) * 0.5)) = floor(fl((s + 1) * 0.5)) = (m + 1) / 2.
                        Proof: fl(s + 1) >= m + 1 by monotone rounding. s <= m + 2 - u, where u is the spacing
                        at m + 2 (odd, so not a power of two: its predecessor is in its binade); m + 3 - u is a
                        float (it is either in the binade of m + 2, or the top of it when m + 3 is a power of
                        two), so fl(s + 1) <= m + 3 - u < m + 3. Halving is exact (R3), and the fused form
                        rounds (s + 1)/2 <= (m + 3 - u)/2, a float, the same way.

For a formula floor(fl(sqrt(fl(a q + b)))) or Door 8's, the step boundaries are squares t^2 of integers in
an arithmetic progression, and the largest argument below a boundary T is T - g for a fixed gap g (g = a
when T = b mod a). R4's conditions depend on t only through its binade and on d, h only through the
rounding of the argument (R1), so the tool checks each binade's worst case, splitting only the binade where
the certificate ends: about 60 checks for double.

    santa fpcert day8               # Door 8's formula: exact for every q up to the certified bound
    santa fpcert isqrt              # floor(sqrt(double(N))) = isqrt(N) up to the certified bound
    santa fpcert check-small        # compare the certified bound with brute force at small precisions
    santa fpcert bench              # certificate time against `santa fpexact` enumeration

Evidence: the rules are proved on paper (above); tests/test_fpcert.py checks every rule against an exact
emulation of p-bit arithmetic, exhaustively for p <= 12, and checks that each certified bound is at or below
the first true failure found by brute force. `santa fpcert rules` also checks R1, R2, R3 and R5 with z3 floating
point at p = 24 and 53 (santa/fpsmt.py): proved (SMT) at full precision when z3 answers unsat.
"""
import argparse
import math
import sys
import time
from fractions import Fraction


# ---------------------------------------------------------------- exact emulation of p-bit floats

class Binary:
    """Round-to-nearest-even arithmetic with p-bit significands and unbounded exponent (no over/underflow)."""

    def __init__(self, p):
        self.p = p

    def round(self, x):
        x = Fraction(x)
        if x == 0:
            return Fraction(0)
        sign = -1 if x < 0 else 1
        x = abs(x)
        e = math.floor(math.log2(x.numerator) - math.log2(x.denominator)) if x.denominator != 1 or x.numerator > 0 else 0
        while Fraction(2) ** e > x:
            e -= 1
        while Fraction(2) ** (e + 1) <= x:
            e += 1
        ulp = Fraction(2) ** (e + 1 - self.p)
        q, r = divmod(x, ulp)
        q = int(q)
        if r * 2 > ulp or (r * 2 == ulp and q % 2 == 1):
            q += 1
        return sign * q * ulp

    def sqrt(self, x):
        """Correctly rounded square root of a nonnegative rational."""
        x = Fraction(x)
        if x == 0:
            return Fraction(0)
        e = (x.numerator.bit_length() - x.denominator.bit_length()) // 2
        while Fraction(4) ** e > x:
            e -= 1
        while Fraction(4) ** (e + 1) <= x:
            e += 1
        # sqrt(x) in [2^e, 2^(e+1)): significand m = floor(sqrt(x) * 2^(p-1-e))
        k = self.p - 1 - e
        y = x * Fraction(4) ** k if k >= 0 else x / Fraction(4) ** (-k)
        m = math.isqrt(y.numerator // y.denominator)
        mid = Fraction(2 * m + 1, 2) ** 2          # compare sqrt(y) with m + 1/2
        if y > mid or (y == mid and m % 2 == 1):
            m += 1
        return Fraction(m) * (Fraction(2) ** -k if k >= 0 else Fraction(2) ** (-k))

    def spacing_below(self, t):
        """Spacing of floats just below a positive float t."""
        t = Fraction(t)
        e = 0
        while Fraction(2) ** e > t:
            e -= 1
        while Fraction(2) ** (e + 1) <= t:
            e += 1
        return Fraction(2) ** (e - self.p) if t == Fraction(2) ** e else Fraction(2) ** (e + 1 - self.p)


# ---------------------------------------------------------------- the rules, as checks

def conv_error(N, p):
    """R1: largest error of converting an integer of magnitude <= N to a p-bit float."""
    N = abs(N)
    if N <= 1 << p:
        return 0
    E = N.bit_length() - 1
    return Fraction(2) ** (E - p)


def sterbenz(xlo, xhi, ylo, yhi):
    """R2: x - y is exact for all x in [xlo, xhi], y in [ylo, yhi] (all positive) when y/2 <= x <= 2y."""
    return xlo > 0 and ylo > 0 and Fraction(yhi, 2) <= xlo and xhi <= 2 * ylo


def sp_below_binade(e, p, power_of_two=False):
    return Fraction(2) ** (e - p) if power_of_two else Fraction(2) ** (e + 1 - p)


def _interval_ok(tlo, thi, p, g, odd=False):
    """R4 for every boundary t in [tlo, thi] (one binade; only odd t when odd), with R1's error at the largest
    argument there."""
    e = tlo.bit_length() - 1
    if odd:
        tlo, thi = tlo | 1, thi - (1 - thi % 2)
        if tlo > thi:
            return True, 'no odd boundary'
        e = tlo.bit_length() - 1
    assert thi.bit_length() - 1 == e
    d = conv_error(thi * thi, p)
    # below: the argument is >= t^2 - d, and t - sqrt(t^2 - d) <= d / (2t - d/t); worst at the smallest t
    for t in ((tlo,) if odd else (tlo, tlo + 1)):
        if t > thi:
            continue
        sp = sp_below_binade(e, p, t == 1 << e)
        if d and not (Fraction(d) / (2 * t - Fraction(d, t)) < sp / 2):
            return False, f'R4 below fails at t = {t} (d = {d})'
    # above: the argument is <= t^2 - (g - d); need (g - d)/t >= sp-(t); worst at the largest t
    h = g - d
    if h <= 0:
        return False, f'R4 above: the rounding error {d} closes the gap {g}'
    for t in {thi, tlo}:
        sp = sp_below_binade(e, p, t == 1 << e)
        if not Fraction(h) / t >= sp:
            return False, f'R4 above fails at t = {t} (h = {h})'
    return True, f'R1 error {d}'


def certify_sqrt_steps(p, g, odd_halving=False):
    """Certify floor-of-sqrt steps: the argument N is an exact integer rounded once to a float (R1); the true
    answer changes at squares t^2, and the largest argument below a boundary T is T - g. With odd_halving the
    formula is Door 8's (answer floor((s + 1)/2), R5, which needs t + 2 < 2^p).

    Boundaries are checked in increasing order, a binade at a time; a binade that fails as a whole is split in
    halves until the first failing boundary is found. Returns (t*, log): every boundary t <= t* satisfies both
    R4 conditions (and R5's bound)."""
    log = []
    best = 0
    e = 0
    while True:
        lo, hi = 1 << e, (1 << (e + 1)) - 1
        if odd_halving and hi + 2 >= 1 << p:
            hi = (1 << p) - 3
            if hi < lo:
                log.append(f'binade 2^{e}: R5 needs t + 2 < 2^{p}: stop')
                return best, log
        stack = [(lo, hi)]
        while stack:
            a, b = stack.pop()
            ok, why = _interval_ok(a, b, p, g, odd_halving)
            if ok:
                best = b
                if (a, b) == (lo, hi):
                    log.append(f'binade 2^{e}: {why}; R4 below and above hold')
                continue
            if a == b:
                log.append(f'binade 2^{e}: {why}; stop (certified t <= {best})')
                return best, log
            m = (a + b) // 2
            stack.append((m + 1, b))
            stack.append((a, m))
        if best < hi:
            return best, log
        e += 1


def day8_certificate(p=53):
    """Door 8: n(q) = least n with n(n + 1)/2 > q, as floor((sqrt(8q + 1) + 1) / 2). Steps: 8q + 1 in
    [(2n - 1)^2, (2n + 1)^2), boundaries odd squares, gap 8 (odd squares are 1 mod 8, as is 8q + 1).
    Returns (largest q certified, log)."""
    tmax, log = certify_sqrt_steps(p, 8, odd_halving=True)
    # every boundary t <= tmax is certified, so every N < tmax^2 ... the step ending at the last certified odd
    # boundary u: q < (u^2 - 1)/8
    u = tmax if tmax % 2 else tmax - 1
    qmax = (u * u - 1) // 8 - 1
    return qmax, log


def isqrt_certificate(p=53):
    """floor(fl(sqrt(fl(N)))) = isqrt(N): boundaries t^2 for every t, gap 1. Returns (largest N certified, log)."""
    tmax, log = certify_sqrt_steps(p, 1)
    return tmax * tmax - 1, log


# ---------------------------------------------------------------- brute force at small precision (for tests)

def day8_formula(B, q, fused=False):
    s = B.sqrt(B.round(8 * q + 1))
    if fused:
        return math.floor(B.round((s + 1) * Fraction(1, 2)))
    return math.floor(B.round(B.round(s + 1) * Fraction(1, 2)))


def day8_true(q):
    n = (math.isqrt(8 * q + 1) + 1) // 2
    return n


def first_failure(f, truth, lo, hi):
    for q in range(lo, hi):
        if f(q) != truth(q):
            return q
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa fpcert', description=__doc__.split('\n\n')[1])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('day8', 'isqrt'):
        s = sub.add_parser(name)
        s.add_argument('--p', type=int, default=53, help='significand bits (53: double)')
        s.add_argument('-v', action='store_true', help='show the per-binade checks')
    sub.add_parser('check-small')
    sub.add_parser('bench')
    sr = sub.add_parser('rules', help='check rules R1, R2, R3 and R5 with z3 floating point at full precision')
    sr.add_argument('--p', type=int, action='append', choices=(24, 53), help='significand bits (default: 24 and 53)')
    sr.add_argument('--timeout', type=float, default=120, help='seconds per rule')
    a = ap.parse_args(argv)
    if a.cmd == 'rules':
        from . import fpsmt
        bad = 0
        for p in a.p or (24, 53):
            for rule, text, verdict in fpsmt.fpcert_rules(p, int(a.timeout * 1000)):
                print(f'p = {p}: {rule} {verdict.upper():15} {text}')
                bad += verdict == 'counterexample'
        print('R4 (the sqrt gap) is not attempted: it mixes real division with floating point; it stays proved on '
              'paper and tested exhaustively for p <= 12')
        return 1 if bad else 0
    if a.cmd in ('day8', 'isqrt'):
        t0 = time.perf_counter()
        bound, log = (day8_certificate if a.cmd == 'day8' else isqrt_certificate)(a.p)
        dt = time.perf_counter() - t0
        if a.v:
            print('\n'.join(log))
        what = 'q' if a.cmd == 'day8' else 'N'
        print(f'{a.cmd}, p = {a.p}: exact for every {what} <= {bound} (about 2^{math.log2(bound + 1):.2f}); '
              f'{len(log)} binade checks, {1e6 * dt:.0f} us')
        return 0
    if a.cmd == 'check-small':
        for p in range(6, 13):
            B = Binary(p)
            qc, _ = day8_certificate(p)
            ff = first_failure(lambda q: day8_formula(B, q), day8_true, 0, 1 << (2 * p - 1))
            nc, _ = isqrt_certificate(p)
            fi = first_failure(lambda n: math.floor(B.sqrt(B.round(n))), math.isqrt, 0, 1 << (p + 3))
            print(f'p = {p:2}: day8 certified q <= {qc:>8}, first failure {ff}; '
                  f'isqrt certified N <= {nc:>8}, first failure {fi}')
        return 0
    if a.cmd == 'bench':
        t0 = time.perf_counter()
        for _ in range(100):
            day8_certificate(53)
        dt = (time.perf_counter() - t0) / 100
        print(f'santa fpcert day8: {1e6 * dt:.0f} us per certificate (Python)')
        print('compare: santa fpexact day8-step checks 2 x 67 million interval ends in C (see its output)')
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
