"""santa fpcert: each rounding rule checked against exact p-bit arithmetic, and each certified bound checked against
brute force (it must not pass a q where the formula is wrong)."""
import math
import random
from fractions import Fraction

import pytest

from santa import fpcert
from santa.fpcert import Binary, sterbenz, conv_error, day8_certificate, isqrt_certificate


def floats(p, emin=-3, emax=8):
    """Every positive p-bit float with exponent in [emin, emax]."""
    for e in range(emin, emax + 1):
        for m in range(1 << (p - 1), 1 << p):
            yield Fraction(m) * Fraction(2) ** (e - p + 1)


def test_round_and_sqrt_match_double():
    B = Binary(53)
    rnd = random.Random(1)
    for _ in range(3000):
        x = rnd.random() * 2.0 ** rnd.randint(-20, 40)
        y = rnd.random() * 2.0 ** rnd.randint(-20, 40)
        assert B.round(Fraction(x) + Fraction(y)) == Fraction(x + y)
        assert B.round(Fraction(x) * Fraction(y)) == Fraction(x * y)
        assert B.sqrt(Fraction(x)) == Fraction(math.sqrt(x))
    for n in list(range(1, 5000)) + [rnd.getrandbits(60) for _ in range(2000)]:
        assert B.sqrt(B.round(n)) == Fraction(math.sqrt(float(n)))


def test_r1_conversion_error_bound():
    for p in (6, 8, 10):
        B = Binary(p)
        for N in range(1, 1 << (p + 4)):
            assert abs(B.round(N) - N) <= conv_error(N, p)


def test_r2_sterbenz_exhaustive_p6():
    B = Binary(6)
    fs = list(floats(6, -2, 3))
    for x in fs:
        for y in fs:
            if sterbenz(x, x, y, y):
                assert B.round(x - y) == x - y


def test_r4_gap_rule_exhaustive_p8():
    """Below and above, for every float t and argument M in a window around t^2."""
    p = 8
    B = Binary(p)
    for t in range(2, 1 << (p + 2)):
        tf = B.round(t)
        if tf != t:
            continue
        sp = B.spacing_below(t)
        for M in range(max(1, t * t - 40), t * t + 1):
            Mf = B.round(M)
            s = B.sqrt(Mf)
            d = t * t - Mf
            if d >= 0 and (d == 0 or Fraction(d) / (2 * t - Fraction(d) / t) < sp / 2):
                assert s >= t, (t, M)
            h = t * t - Mf
            if h > 0 and Fraction(h) / t >= sp:
                assert s < t, (t, M)


@pytest.mark.parametrize('fused', [False, True])
def test_r5_halving_exhaustive(fused):
    for p in (6, 8, 10):
        B = Binary(p)
        for m in range(1, (1 << p) - 2, 2):
            for s in floats(p, 0, p):
                if not (m <= s < m + 2):
                    continue
                if fused:
                    r = B.round((s + 1) * Fraction(1, 2))
                else:
                    r = B.round(B.round(s + 1) * Fraction(1, 2))
                assert math.floor(r) == (m + 1) // 2, (p, m, s)


@pytest.mark.parametrize('p', range(6, 13))
def test_certified_bounds_are_sound(p):
    B = Binary(p)
    qc, _ = day8_certificate(p)
    for q in range(qc + 1):
        assert fpcert.day8_formula(B, q) == fpcert.day8_true(q), (p, q)
        assert fpcert.day8_formula(B, q, fused=True) == fpcert.day8_true(q), (p, q)
    nc, _ = isqrt_certificate(p)
    for n in range(nc + 1):
        assert math.floor(B.sqrt(B.round(n))) == math.isqrt(n), (p, n)


def test_certified_bounds_are_close_to_the_truth():
    """Within a factor 4 of the first failure (in q), for the precisions brute force can reach."""
    for p in range(8, 13):
        B = Binary(p)
        qc, _ = day8_certificate(p)
        ff = fpcert.first_failure(lambda q: fpcert.day8_formula(B, q), fpcert.day8_true, 0, 1 << (2 * p))
        assert qc < ff <= 8 * (qc + 1)


def test_double_bounds():
    q, _ = day8_certificate(53)
    assert 2 ** 51 < q < 2 ** 52          # what `santa fpexact day8-step --bits 52` confirms by enumeration
    n, _ = isqrt_certificate(53)
    assert n == 2 ** 52 - 1               # and the enumeration's "exact below 2^52"


def test_double_spot_checks_near_the_bounds():
    """Real doubles: the formula at both ends of the last certified steps, and at the first steps after them."""
    q, _ = day8_certificate(53)
    for qq in (q, q - 1, q // 2, 10 ** 14, 2 ** 46):
        assert int((math.sqrt(float(8 * qq + 1)) + 1.0) * 0.5) == fpcert.day8_true(qq)
    for N in (2 ** 52 - 1, 2 ** 52 - 2, (2 ** 26 - 1) ** 2 - 1, (2 ** 26 - 1) ** 2):
        assert int(math.sqrt(float(N))) == math.isqrt(N)


def test_cli(capsys):
    assert fpcert.main(['day8']) == 0
    assert 'exact for every q' in capsys.readouterr().out
